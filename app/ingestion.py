import argparse
import hashlib
import os
import re
import sys
import uuid
import csv
import json
import time
import httpx

from pathlib import Path
from collections.abc import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf

from llama_index.core import (
    Document,
    Settings,
    StorageContext,
    VectorStoreIndex
)
from llama_index.core.node_parser import (
    SemanticSplitterNodeParser,
    SentenceSplitter
)
from llama_index.core.schema import TextNode
from qdrant_client import QdrantClient
from qdrant_client.http.models import FieldCondition, Filter, MatchValue

from app.config import get_embedding_model
from app.config import LLAMA_PARSE_API_KEY
from app.vector_store import (
    QDRANT_COLLECTION,
    active_collection_name,
    create_qdrant_client,
    create_qdrant_vector_store,
    delete_active_qdrant_collection,
    load_qdrant_index,
    prepare_node_for_qdrant,
    promote_qdrant_collection,
)

DATA_DIR = Path(os.getenv("PAK_RIGHTS_DATA_DIR", str(PROJECT_ROOT / "data")))
STORAGE_DIR = PROJECT_ROOT / "storage" / "vector_index"
INGESTION_MANIFEST_NAME = "ingestion_manifest.json"

SEMANTIC_SPLIT_MIN_TOKENS = 400
MAX_FALLBACK_CHUNK_TOKENS = 850
OCR_MIN_PAGE_CHARS = 100

PART_RE = re.compile(
    r"^PART\s+([A-Z0-9IVXLCDM]+)\.?\s*(.*)$"
)
CHAPTER_RE = re.compile(
    r"^CHAPTER(?:\s*[-–]\s*|\s+)?"
    r"([A-Za-z0-9]+(?:\s*[-–]\s*[A-Za-z0-9]+)?)\.?\s*(.*)$"
)
SCHEDULE_RE = re.compile(
    r"^(?:\d+\[\s*)?(?:(FIRST|SECOND|THIRD|FOURTH|FIFTH)\s+)?"
    r"SCHEDULE(?![A-Z])\s*[-–]?\s*([A-Z0-9IVXLCDM]+)?"
    r"\s*[.\-–\]\[]?\s*(.*)$"
)
ANNEX_RE = re.compile(r"^(?:\d+\[\s*)?ANNEX\b(.*)$")
PROVISION_RE = re.compile(
    r"^(?:\d+\[\s*)?"
    r"(?P<number>\d{1,3}(?:\s*[-–]?\s*[A-Za-z]{1,2})?)"
    r"\s*\.\s*(?P<title>.*)$"
)


def _normalize_for_match(value: str) -> str:
    value = re.sub(r"\.(pdf|PDF)$", "", value or "", flags=re.IGNORECASE)
    value = re.sub(r"\[[^\]]+\]\s*$", "", value)
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip().upper()


def _load_pdf_path_rename_map() -> dict[str, str]:
    map_path = DATA_DIR / ".pdf_path_map.json"
    if not map_path.is_file():
        return {}

    try:
        data = json.loads(map_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}

    renames = data.get("renames", {})
    return renames if isinstance(renames, dict) else {}


def _load_province_manifest_metadata() -> dict[str, dict[str, str]]:
    metadata_by_key: dict[str, dict[str, str]] = {}
    provinces_dir = DATA_DIR / "Provinces"

    if not provinces_dir.exists():
        return metadata_by_key

    for province_dir in provinces_dir.iterdir():
        if not province_dir.is_dir():
            continue
        manifest_path = province_dir / "_manifest.csv"
        if not manifest_path.exists():
            continue

        with manifest_path.open("r", encoding="utf-8-sig", newline="") as manifest:
            for row in csv.DictReader(manifest):
                title = row.get("Title") or ""
                cache_name = row.get("CacheName") or ""
                metadata = {
                    "province": province_dir.name,
                    "jurisdiction": province_dir.name,
                    "department": (
                        row.get("Departments")
                        or row.get("Department")
                        or row.get("Categories")
                        or ""
                    ).strip(),
                    "law_type": (
                        row.get("TypeName")
                        or row.get("Types")
                        or ""
                    ).strip(),
                    "publication_date": (row.get("Date") or "").strip(),
                    "language": (row.get("Language") or "").strip(),
                    "manifest_status": (row.get("Status") or "").strip(),
                    "manifest_title": title.strip(),
                }

                for key in (title, cache_name):
                    normalized = _normalize_for_match(Path(key).stem)
                    if normalized:
                        metadata_by_key.setdefault(normalized, metadata)

    for original_relative, shortened_relative in _load_pdf_path_rename_map().items():
        original_name = _normalize_for_match(Path(original_relative).stem)
        shortened_name = _normalize_for_match(Path(shortened_relative).stem)
        metadata = metadata_by_key.get(original_name) or metadata_by_key.get(shortened_name)
        if metadata:
            metadata_by_key.setdefault(original_name, metadata)

    return metadata_by_key


_PROVINCE_MANIFEST_METADATA = _load_province_manifest_metadata()


def _get_pdf_metadata(pdf_path: Path) -> dict[str, str]:
    normalized_name = _normalize_for_match(pdf_path.stem)
    manifest_metadata = _PROVINCE_MANIFEST_METADATA.get(normalized_name, {})

    try:
        relative_parts = pdf_path.relative_to(DATA_DIR).parts
    except ValueError:
        relative_parts = pdf_path.parts

    province = manifest_metadata.get("province", "")
    if not province:
        try:
            province_index = list(relative_parts).index("Provinces")
            province = relative_parts[province_index + 1]
        except (ValueError, IndexError):
            province = ""

    return {
        "province": province,
        "jurisdiction": manifest_metadata.get("jurisdiction", province),
        "department": manifest_metadata.get("department", ""),
        "law_type": manifest_metadata.get("law_type", ""),
        "publication_date": manifest_metadata.get("publication_date", ""),
        "language": manifest_metadata.get("language", ""),
        "manifest_status": manifest_metadata.get("manifest_status", ""),
    }


def _normalize_line(line: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        line.replace("\u00ad", "").replace("\u00a0", " ").replace("\u200b", "")
    ).strip()


def _find_body_start(pages: list[str]) -> tuple[int, int]:
    for page_index, page_text in enumerate(pages):
        lines = page_text.splitlines()
        for line_index, line in enumerate(lines):
            normalized = _normalize_line(line)
            if re.match(r"^preamble\b", normalized, re.IGNORECASE):
                return page_index, line_index

            if re.search(r"\bwhereas\b", normalized, re.IGNORECASE):
                following_text = "\n".join(lines[line_index:])
                if re.search(r"\benacted\b", following_text, re.IGNORECASE):
                    return page_index, line_index

    return 0, 0


def _parse_provision_heading(
    lines: list[str],
    line_index: int
) -> tuple[str, str] | None:
    line = _normalize_line(lines[line_index])
    match = PROVISION_RE.match(line)

    if match:
        number = re.sub(r"\s+", "", match.group("number")).replace("–", "-").upper()
        return number, match.group("title").strip()

    number_match = re.match(r"^(\d{1,3})\s*(?:[-–]\s*)?$", line)
    if number_match and line_index + 1 < len(lines):
        letter_match = re.match(
            r"^([A-Z]{1,2})\s*\.?\s*$",
            _normalize_line(lines[line_index + 1]),
            re.IGNORECASE
        )
        if letter_match:
            title = ""
            if line_index + 2 < len(lines):
                title = _normalize_line(lines[line_index + 2])
            return f"{number_match.group(1)}-{letter_match.group(1).upper()}", title

    return None


def _source_path(pdf_path: Path) -> str:
    resolved_path = pdf_path.resolve()
    try:
        return resolved_path.relative_to(DATA_DIR.resolve()).as_posix()
    except ValueError:
        return resolved_path.as_posix()


def _context_prefix(
    act_title: str,
    part_number: str | None,
    part_title: str | None,
    chapter_number: str | None,
    chapter_title: str | None,
    provision_type: str,
    provision_number: str,
    provision_title: str
) -> str:
    context = [act_title]
    if part_number:
        part = f"Part {part_number}"
        if part_title:
            part += f": {part_title}"
        context.append(part)
    if chapter_number:
        chapter = f"Chapter {chapter_number}"
        if chapter_title:
            chapter += f": {chapter_title}"
        context.append(chapter)

    if provision_type == "article":
        label = f"Article {provision_number}"
    elif provision_type == "section":
        label = f"Section {provision_number}"
    else:
        label = provision_number
    if provision_title:
        label += f": {provision_title}"
    context.append(label)
    return "\n".join(context)


def _parse_pdf_pages(pdf_path: Path, pages: list[str]) -> list[Document]:
    start_page, start_line = _find_body_start(pages)
    pdf_metadata = _get_pdf_metadata(pdf_path)
    provision_type = (
        "article"
        if "constitution" in pdf_path.stem.lower()
        else "section"
    )
    source_lines = []

    for page_index in range(start_page, len(pages)):
        lines = pages[page_index].splitlines()
        line_start = start_line if page_index == start_page else 0
        for line in lines[line_start:]:
            normalized = _normalize_line(line)
            if normalized:
                source_lines.append((normalized, page_index + 1))
    source_text_lines = [line for line, _ in source_lines]

    documents = []
    current = None
    part_number = None
    part_title = None
    chapter_number = None
    chapter_title = None
    pending_heading = None
    in_schedule = False

    def flush_current():
        nonlocal current
        if current is None:
            return

        body = "\n".join(line for line, _ in current["lines"]).strip()
        if body:
            page_numbers = [page for _, page in current["lines"]]
            sequence = len(documents) + 1
            source_path = _source_path(pdf_path)
            provision_id = hashlib.sha256(
                f"{source_path}|{current['number']}|{min(page_numbers)}|{sequence}".encode(
                    "utf-8"
                )
            ).hexdigest()[:20]
            prefix = _context_prefix(
                pdf_path.stem,
                part_number,
                part_title,
                chapter_number,
                chapter_title,
                current["type"],
                current["number"],
                current["title"]
            )
            metadata = {
                "file_name": pdf_path.name,
                "source_path": source_path,
                "act_title": pdf_path.stem,
                "document_type": (
                    "act" if pdf_path.parent == DATA_DIR else pdf_path.parent.name
                ),
                "province": pdf_metadata["province"],
                "jurisdiction": pdf_metadata["jurisdiction"],
                "department": pdf_metadata["department"],
                "law_type": pdf_metadata["law_type"],
                "publication_date": pdf_metadata["publication_date"],
                "language": pdf_metadata["language"],
                "manifest_status": pdf_metadata["manifest_status"],
                "provision_type": current["type"],
                "provision_number": current["number"],
                "provision_id": provision_id,
                "page": min(page_numbers),
                "page_start": min(page_numbers),
                "page_end": max(page_numbers)
            }
            optional_metadata = {
                "part_number": part_number,
                "part_title": part_title,
                "chapter_number": chapter_number,
                "chapter_title": chapter_title,
                "provision_title": current["title"],
                "parent_provision_id": provision_id
            }
            metadata.update({
                key: value
                for key, value in optional_metadata.items()
                if value
            })
            documents.append(
                Document(
                    id_=provision_id,
                    text=f"{prefix}\n\n{body}",
                    metadata=metadata
                )
            )

        current = None

    for line_index, (line, page_number) in enumerate(source_lines):
        part_match = PART_RE.match(line)
        if part_match:
            if in_schedule:
                current["lines"].append((line, page_number))
                continue
            flush_current()
            part_number = part_match.group(1).upper()
            part_title = part_match.group(2).strip() or None
            chapter_number = None
            chapter_title = None
            pending_heading = "part"
            in_schedule = False
            continue

        chapter_match = CHAPTER_RE.match(line)
        if chapter_match:
            if in_schedule:
                current["lines"].append((line, page_number))
                continue
            flush_current()
            chapter_number = chapter_match.group(1).upper()
            chapter_title = chapter_match.group(2).strip() or None
            pending_heading = "chapter"
            in_schedule = False
            continue

        schedule_match = SCHEDULE_RE.match(line)
        if schedule_match:
            flush_current()
            schedule_number = (
                schedule_match.group(1)
                or schedule_match.group(2)
                or "Unnumbered"
            )
            schedule_title = schedule_match.group(3).strip(" .-–[]")
            current = {
                "type": "schedule",
                "number": f"Schedule {schedule_number.upper()}",
                "title": schedule_title,
                "lines": [(line, page_number)]
            }
            pending_heading = None
            in_schedule = True
            continue

        annex_match = ANNEX_RE.match(line)
        if annex_match:
            flush_current()
            current = {
                "type": "annex",
                "number": "Annex",
                "title": annex_match.group(1).strip(" .-–[]"),
                "lines": [(line, page_number)]
            }
            pending_heading = None
            in_schedule = True
            continue

        if pending_heading:
            if not _parse_provision_heading(
                source_text_lines,
                line_index
            ):
                if pending_heading == "part":
                    part_title = " ".join(
                        value for value in (part_title, line) if value
                    )
                else:
                    chapter_title = " ".join(
                        value for value in (chapter_title, line) if value
                    )
                continue
            pending_heading = None

        if not in_schedule:
            provision = _parse_provision_heading(
                source_text_lines,
                line_index
            )
            if provision:
                flush_current()
                provision_number, provision_title = provision
                current = {
                    "type": provision_type,
                    "number": provision_number,
                    "title": provision_title,
                    "lines": [(line, page_number)]
                }
                continue

        if current is None:
            current = {
                "type": "preamble",
                "number": "Preamble",
                "title": "Preamble",
                "lines": []
            }
        current["lines"].append((line, page_number))

    flush_current()
    return documents


def _extract_pdf_pages(pdf_path: Path) -> tuple[list[str], dict[str, int]]:
    pages = []
    llamaparse_page_count = 0
    sparse_page_count = 0

    with pymupdf.open(pdf_path) as pdf:
        for page in pdf:
            extracted = page.get_text("text").strip()
            if len(extracted) < OCR_MIN_PAGE_CHARS:
                sparse_page_count += 1
            pages.append(extracted)

    if sparse_page_count and LLAMA_PARSE_API_KEY:
        pass
        # try:
        #     headers = {"Authorization": f"Bearer {LLAMA_PARSE_API_KEY}"}
        #     configuration = json.dumps({
        #         "tier": "agentic",
        #         "version": "latest",
        #     })

        #     with httpx.Client(timeout=120.0) as client:
        #         with pdf_path.open("rb") as pdf_file:
        #             upload = client.post(
        #                 "https://api.cloud.llamaindex.ai/api/v2/parse/upload",
        #                 headers=headers,
        #                 files={"file": (pdf_path.name, pdf_file, "application/pdf")},
        #                 data={"configuration": configuration},
        #             )
        #         upload.raise_for_status()
        #         job_id = upload.json()["id"]

        #         for _ in range(180):
        #             status_response = client.get(
        #                 f"https://api.cloud.llamaindex.ai/api/v2/parse/{job_id}",
        #                 headers=headers,
        #                 params={"expand": "text"},
        #                 timeout=120.0,
        #             )
        #             status_response.raise_for_status()
        #             result = status_response.json()
        #             status = result["job"]["status"]
        #             if status == "COMPLETED":
        #                 parsed = result.get("text")
        #                 if parsed:
        #                     for parsed_page in parsed["pages"]:
        #                         page_number = parsed_page["page_number"]
        #                         parsed_text = parsed_page.get("text", "").strip()
        #                         page_index = page_number - 1
        #                         if parsed_text and 0 <= page_index < len(pages):
        #                             pages[page_index] = parsed_text
        #                             llamaparse_page_count += 1
        #                 break
        #             if status in ("FAILED", "CANCELLED"):
        #                 raise RuntimeError(
        #                     result["job"].get("error_message")
        #                     or f"LlamaParse job ended with status {status}"
        #                 )
        #             time.sleep(2)
        #         else:
        #             raise TimeoutError(
        #                 f"LlamaParse job {job_id} exceeded 6 minutes"
        #             )
        # except Exception as error:
        #     print(
        #         f"LlamaParse checkpoint: parsing failed for {pdf_path.name}: "
        #         f"{error}",
        #         flush=True,
        #     )
    elif sparse_page_count:
        print(
            f"LlamaParse checkpoint: no API key configured; "
            f"skipping OCR for {pdf_path.name}",
            flush=True,
        )

    return pages, {
        "sparse_pages": sparse_page_count,
        "ocr_pages": llamaparse_page_count,
    }


def _validate_pdf_paths(pdf_paths: Sequence[str | Path]) -> list[Path]:
    print(
        f"Validating {len(pdf_paths)} PDF path(s) for ingestion",
        flush=True,
    )
    validated_paths = []
    for pdf_path in pdf_paths:
        resolved_path = Path(pdf_path).expanduser().resolve()

        if resolved_path.is_dir():
            discovered = (
                candidate
                for candidate in resolved_path.rglob("*")
                if candidate.is_file()
                and candidate.suffix.lower() == ".pdf"
            )
            for candidate in discovered:
                validated_paths.append(candidate.resolve())
            continue

        if resolved_path.suffix.lower() != ".pdf":
            raise ValueError(
                f"Expected a PDF file or directory: {resolved_path}"
            )
        if not resolved_path.is_file():
            raise FileNotFoundError(f"PDF file does not exist: {resolved_path}")
        validated_paths.append(resolved_path)

    return sorted(set(validated_paths), key=str)


def _windows_extended_path(path: Path) -> str:
    if os.name != "nt":
        return str(path)
    absolute = str(path.resolve())
    if absolute.startswith("\\\\?\\"):
        return absolute
    return "\\\\?\\" + absolute


def _safe_pdf_name(stem: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", " ", stem).strip()
    stem = re.sub(r"\s+", " ", stem)
    return (stem[:55].rstrip() or "PDF")


def _shorten_overlong_pdf_paths(threshold: int = 240) -> int:
    if os.name != "nt" or not DATA_DIR.is_dir():
        return 0

    map_path = DATA_DIR / ".pdf_path_map.json"
    path_map: dict[str, object] = {"renames": {}}
    if map_path.is_file():
        try:
            loaded = json.loads(map_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                path_map = loaded
        except (json.JSONDecodeError, OSError):
            pass

    renames = path_map.setdefault("renames", {})
    if not isinstance(renames, dict):
        renames = {}
        path_map["renames"] = renames

    renamed_count = 0
    for pdf_path in DATA_DIR.rglob("*.pdf"):
        absolute = str(pdf_path.resolve())
        if len(absolute) < threshold:
            continue

        relative_old = pdf_path.relative_to(DATA_DIR).as_posix()
        digest = hashlib.sha1(relative_old.encode("utf-8")).hexdigest()[:10]
        stem = _safe_pdf_name(pdf_path.stem)

        suffix = 1
        while True:
            suffix_text = "" if suffix == 1 else f"-{suffix}"
            destination = pdf_path.parent / f"{stem}-{digest}{suffix_text}.pdf"
            if not destination.exists():
                break
            suffix += 1

        try:
            os.rename(
                _windows_extended_path(pdf_path),
                _windows_extended_path(destination),
            )
        except OSError:
            continue

        renames[relative_old] = destination.relative_to(DATA_DIR).as_posix()
        renamed_count += 1

    if renamed_count:
        try:
            map_path.write_text(
                json.dumps(path_map, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass

    return renamed_count


def _all_pdf_paths() -> list[Path]:
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Corpus directory does not exist: {DATA_DIR}. "
            "Mount the law corpus there or set PAK_RIGHTS_DATA_DIR."
        )

    renamed_count = _shorten_overlong_pdf_paths()
    if renamed_count:
        print(
            f"PDF path normalization checkpoint: shortened {renamed_count} path(s)",
            flush=True,
        )
    return _validate_pdf_paths(list(DATA_DIR.rglob("*.pdf")))


def load_pdfs(pdf_paths: Sequence[str | Path] | None = None) -> list[Document]:
    documents = []
    if pdf_paths is None:
        pdf_paths = _all_pdf_paths()
    else:
        pdf_paths = _validate_pdf_paths(pdf_paths)
    zero_provision_files = 0
    scanned_page_count = 0
    print(
        f"PDF discovery complete: found {len(pdf_paths)} PDF(s)",
        flush=True,
    )

    for pdf_index, pdf_path in enumerate(pdf_paths, start=1):
        print(
            f"PDF [{pdf_index}/{len(pdf_paths)}] starting extraction: {pdf_path.name}",
            flush=True,
        )
        pages, extraction_stats = _extract_pdf_pages(pdf_path)
        scanned_page_count += extraction_stats["ocr_pages"]
        if extraction_stats["ocr_pages"]:
            print(
                f"PDF [{pdf_index}/{len(pdf_paths)}] LlamaParse recovered "
                f"{extraction_stats['ocr_pages']} page(s): {pdf_path.name}",
                flush=True,
            )
        print(
            f"PDF [{pdf_index}/{len(pdf_paths)}] extracted {len(pages)} page(s): {pdf_path.name}",
            flush=True,
        )
        parsed_documents = _parse_pdf_pages(pdf_path, pages)
        if not parsed_documents:
            zero_provision_files += 1
            print(
                f"PDF validation warning: no provisions parsed "
                f"(sparse_pages={extraction_stats['sparse_pages']}): "
                f"{pdf_path}",
                flush=True,
            )
        documents.extend(parsed_documents)
        print(
            f"PDF [{pdf_index}/{len(pdf_paths)}] parsed {len(parsed_documents)} "
            f"legal provision(s): {pdf_path.name}",
            flush=True,
        )

    print(
        f"PDF parsing checkpoint: extracted {len(documents)} legal provision(s) "
        f"from {len(pdf_paths)} PDF(s)",
        flush=True,
    )
    print(
        f"PDF validation summary: LlamaParse_pages={scanned_page_count} "
        f"files_without_provisions={zero_provision_files}",
        flush=True,
    )
    return documents


def _token_count(text: str) -> int:
    return len(Settings.tokenizer(text))


def _node_id(provision_id: str, chunk_index: int) -> str:
    return hashlib.sha256(
        f"{provision_id}|{chunk_index}".encode("utf-8")
    ).hexdigest()


def _build_nodes(documents: list[Document]) -> list[TextNode]:
    print(
        f"Chunking checkpoint: starting {len(documents)} legal provision(s)",
        flush=True,
    )
    semantic_splitter = SemanticSplitterNodeParser(
        embed_model=Settings.embed_model,
        breakpoint_percentile_threshold=95
    )
    safety_splitter = SentenceSplitter(
        chunk_size=MAX_FALLBACK_CHUNK_TOKENS,
        chunk_overlap=0
    )
    nodes = []

    for document_index, document in enumerate(documents, start=1):
        token_count = _token_count(document.text)
        if token_count > SEMANTIC_SPLIT_MIN_TOKENS:
            print(
                f"Semantic split [{document_index}/{len(documents)}]: "
                f"{document.metadata.get('file_name')} "
                f"{document.metadata.get('provision_number')} ({token_count} tokens)",
                flush=True,
            )
            semantic_nodes = semantic_splitter.get_nodes_from_documents([document])
            chunks = []
            for semantic_node in semantic_nodes:
                if _token_count(semantic_node.text) > MAX_FALLBACK_CHUNK_TOKENS:
                    chunks.extend(
                        (text, "token_safety")
                        for text in safety_splitter.split_text(semantic_node.text)
                    )
                else:
                    chunks.append((semantic_node.text, "semantic"))
        else:
            chunks = [(document.text, "provision")]

        for chunk_index, (text, strategy) in enumerate(chunks):
            metadata = dict(document.metadata)
            metadata["chunk_index"] = chunk_index
            metadata["chunking_strategy"] = strategy
            nodes.append(
                TextNode(
                    id_=_node_id(document.metadata["provision_id"], chunk_index),
                    text=text,
                    metadata=metadata
                )
            )

        if document_index % 100 == 0 or document_index == len(documents):
            print(
                f"Chunking checkpoint: processed {document_index}/{len(documents)} "
                f"provisions; generated {len(nodes)} chunk(s)",
                flush=True,
            )

    print(
        f"Chunking complete: generated {len(nodes)} chunk(s) "
        f"from {len(documents)} provision(s)",
        flush=True,
    )
    return nodes


def _file_fingerprint(pdf_path: Path) -> str:
    digest = hashlib.sha256()
    with pdf_path.open("rb") as pdf_file:
        for block in iter(lambda: pdf_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_manifest_path() -> Path:
    return STORAGE_DIR.parent / INGESTION_MANIFEST_NAME


def _load_source_fingerprints() -> dict[str, str | None]:
    manifest_path = _source_manifest_path()
    if not manifest_path.exists():
        manifest_path = STORAGE_DIR / INGESTION_MANIFEST_NAME
    if not manifest_path.exists():
        return {}

    with manifest_path.open("r", encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    if not isinstance(manifest, dict) or not isinstance(
        manifest.get("sources"),
        dict,
    ):
        raise ValueError(
            f"Invalid ingestion manifest: expected a sources map in {manifest_path}"
        )
    sources = manifest["sources"]
    if any(
        not isinstance(source_path, str)
        or fingerprint is not None
        and not isinstance(fingerprint, str)
        for source_path, fingerprint in sources.items()
    ):
        raise ValueError(f"Invalid source entry in ingestion manifest: {manifest_path}")
    return dict(sources)


def _persist_source_fingerprints(
    source_fingerprints: dict[str, str | None],
) -> None:
    manifest_path = _source_manifest_path()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = manifest_path.with_name(
        f".{manifest_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("w", encoding="utf-8") as manifest_file:
            json.dump(
                {
                    "version": 1,
                    "sources": source_fingerprints,
                },
                manifest_file,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        os.replace(temporary_path, manifest_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _load_existing_index(
    embed_model=None,
    *,
    client: QdrantClient | None = None,
) -> VectorStoreIndex | None:
    return load_qdrant_index(embed_model=embed_model, client=client)


def _delete_source_vectors(
    client: QdrantClient,
    source_paths: set[str],
) -> None:
    for source_path in source_paths:
        client.delete(
            collection_name=QDRANT_COLLECTION,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="source_path",
                        match=MatchValue(value=source_path),
                    )
                ]
            ),
            wait=True,
        )


def ingest_documents(
    pdf_paths: Sequence[str | Path] | None = None,
    *,
    full_rebuild: bool = False,
) -> VectorStoreIndex:
    incremental = not full_rebuild and pdf_paths is not None
    cli_args = ", ".join(str(path) for path in pdf_paths) if pdf_paths else ""
    print(
        "Ingestion checkpoint: starting "
        f"mode={'incremental' if incremental else 'full-rebuild'} "
        f"full_rebuild={full_rebuild} cli_arg={cli_args}",
        flush=True,
    )

    if full_rebuild and pdf_paths is not None:
        raise ValueError("Full rebuild mode does not accept specific PDF paths.")

    rebuild = full_rebuild or pdf_paths is None
    paths = _all_pdf_paths() if rebuild else _validate_pdf_paths(pdf_paths)
    if not paths:
        raise ValueError("No PDF files were provided for ingestion.")

    client = create_qdrant_client()
    collection_exists = client.collection_exists(QDRANT_COLLECTION)
    if not rebuild and not collection_exists:
        raise FileNotFoundError(
            "No Qdrant collection was found. Run the legacy migration or "
            "--full-rebuild first."
        )

    print("Ingestion checkpoint: loading embedding model", flush=True)
    embed_model = get_embedding_model()
    Settings.embed_model = embed_model
    print("Ingestion checkpoint: embedding model ready", flush=True)

    existing_index = (
        None
        if rebuild
        else _load_existing_index(embed_model=embed_model, client=client)
    )
    if not rebuild and existing_index is None:
        raise RuntimeError(
            f"Qdrant collection {QDRANT_COLLECTION!r} exists but could not "
            "be loaded as a vector index."
        )

    source_fingerprints = {} if rebuild else _load_source_fingerprints()
    requested_fingerprints = {
        _source_path(pdf_path): _file_fingerprint(pdf_path)
        for pdf_path in paths
    }

    paths_to_process = paths
    if not rebuild:
        paths_to_process = [
            pdf_path
            for pdf_path in paths
            if source_fingerprints.get(_source_path(pdf_path))
            != requested_fingerprints[_source_path(pdf_path)]
        ]
        if not paths_to_process:
            print("Ingestion checkpoint: all requested PDFs are unchanged", flush=True)
            return existing_index

    documents = load_pdfs(paths_to_process)
    if not documents:
        raise ValueError("No extractable legal PDF text found.")
    processed_source_paths = {
        document.metadata["source_path"]
        for document in documents
    }
    requested_source_paths = {
        _source_path(pdf_path)
        for pdf_path in paths_to_process
    }
    unparsed_source_paths = requested_source_paths - processed_source_paths
    if not rebuild and unparsed_source_paths:
        print(
            "Ingestion checkpoint: skipping PDFs with no parsed provisions: "
            + ", ".join(sorted(unparsed_source_paths)),
            flush=True,
        )
        source_fingerprints.update({
            source_path: requested_fingerprints[source_path]
            for source_path in unparsed_source_paths
        })

    nodes = _build_nodes(documents)
    if not nodes:
        raise ValueError("No legal chunks were generated from the source PDFs.")

    print(
        f"Ingestion checkpoint: starting vector index construction "
        f"for {len(nodes)} chunk(s)",
        flush=True,
    )
    for node in nodes:
        prepare_node_for_qdrant(node)

    if rebuild:
        staging_collection = f"{QDRANT_COLLECTION}__rebuild_{uuid.uuid4().hex}"
        vector_store = create_qdrant_vector_store(
            client,
            collection_name=staging_collection,
        )
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store
        )
        try:
            VectorStoreIndex(
                nodes,
                storage_context=storage_context,
                show_progress=True,
            )
            promote_qdrant_collection(client, staging_collection)
        except Exception:
            if (
                active_collection_name(client) != staging_collection
                and client.collection_exists(staging_collection)
            ):
                client.delete_collection(staging_collection)
            raise
        index = load_qdrant_index(embed_model=embed_model, client=client)
        if index is None:
            raise RuntimeError("Qdrant collection promotion completed without an active index.")
        source_fingerprints = requested_fingerprints
    else:
        if existing_index is None:
            raise RuntimeError(
                f"Qdrant collection {QDRANT_COLLECTION!r} exists but could not "
                "be loaded as a vector index."
            )
        _delete_source_vectors(client, processed_source_paths)
        existing_index.insert_nodes(nodes, show_progress=True)
        index = existing_index
        source_fingerprints.update({
            source_path: requested_fingerprints[source_path]
            for source_path in processed_source_paths
        })

    print("Ingestion checkpoint: vector index construction complete", flush=True)
    _persist_source_fingerprints(source_fingerprints)

    semantic_count = sum(
        node.metadata.get("chunking_strategy") == "semantic"
        for node in nodes
    )
    fallback_count = sum(
        node.metadata.get("chunking_strategy") == "token_safety"
        for node in nodes
    )
    print(f"Ingestion summary: legal provisions={len(documents)}", flush=True)
    print(f"Ingestion summary: chunks={len(nodes)}", flush=True)
    print(f"Ingestion summary: semantic_chunks={semantic_count}", flush=True)
    print(f"Ingestion summary: token_safety_chunks={fallback_count}", flush=True)
    print("Ingestion complete: index saved successfully", flush=True)

    return index


def reset_index() -> None:
    client = create_qdrant_client()
    if client.collection_exists(QDRANT_COLLECTION):
        delete_active_qdrant_collection(client)
        print(
            f"Qdrant index reset: removed collection {QDRANT_COLLECTION}",
            flush=True,
        )
    else:
        print(
            f"Qdrant index reset: no collection named {QDRANT_COLLECTION}",
            flush=True,
        )
    manifest_path = _source_manifest_path()
    if manifest_path.exists():
        manifest_path.unlink()
    print(
        "Legacy JSON index and source PDFs were left untouched. "
        "Run --full-rebuild to repopulate Qdrant before starting the API.",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Incrementally update, rebuild, or reset the Qdrant vector index."
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--incremental",
        nargs="+",
        metavar="PDF_OR_FOLDER",
        type=Path,
        help="Add or update specified PDF files or folders (recursive).",
    )
    modes.add_argument(
        "--full-rebuild",
        action="store_true",
        help="Rebuild the index from all PDFs under PAK_RIGHTS_DATA_DIR.",
    )
    modes.add_argument(
        "--reset",
        action="store_true",
        help="Remove the active Qdrant collection; keep the legacy JSON index.",
    )
    args = parser.parse_args(argv)

    if args.reset:
        reset_index()
    elif args.incremental is not None:
        ingest_documents(args.incremental)
    else:
        ingest_documents(full_rebuild=True)


if __name__ == "__main__":
    main()
