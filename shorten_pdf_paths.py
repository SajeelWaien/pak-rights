import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("PAK_RIGHTS_DATA_DIR", str(PROJECT_ROOT / "data")))
MAP_PATH = DATA_DIR / ".pdf_path_map.json"


def extended_path(path: Path) -> str:
    if sys.platform != "win32":
        return str(path)
    absolute = str(path.resolve())
    if absolute.startswith("\\\\?\\"):
        return absolute
    return "\\\\?\\" + absolute


def safe_name(stem: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", " ", stem).strip()
    stem = re.sub(r"\s+", " ", stem)
    return stem[:80].rstrip()


def load_map() -> dict:
    if not MAP_PATH.is_file():
        return {"renames": {}}
    try:
        return json.loads(MAP_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"renames": {}}


def save_map(path_map: dict) -> None:
    MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    MAP_PATH.write_text(
        json.dumps(path_map, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Shorten Windows PDF paths safely.")
    parser.add_argument("--apply", action="store_true", help="Apply renames.")
    parser.add_argument("--threshold", type=int, default=240)
    args = parser.parse_args()

    if not DATA_DIR.is_dir():
        raise SystemExit(f"Corpus directory does not exist: {DATA_DIR}")

    path_map = load_map()
    renames: dict[str, str] = path_map.setdefault("renames", {})
    candidates = []

    for pdf in DATA_DIR.rglob("*.pdf"):
        absolute = str(pdf.resolve())
        if len(absolute) >= args.threshold:
            candidates.append(pdf)

    if not candidates:
        print("No PDF paths exceed the threshold.")
        return

    for pdf in candidates:
        relative_old = pdf.relative_to(DATA_DIR).as_posix()
        digest = hashlib.sha1(relative_old.encode("utf-8")).hexdigest()[:10]
        stem = safe_name(pdf.stem) or "PDF"
        stem = stem[:55].rstrip()
        new_name = f"{stem}-{digest}.pdf"
        destination = pdf.parent / new_name

        suffix = 2
        while destination.exists() or renames.get(relative_old) == destination.relative_to(DATA_DIR).as_posix():
            new_name = f"{stem}-{digest}-{suffix}.pdf"
            destination = pdf.parent / new_name
            suffix += 1

        relative_new = destination.relative_to(DATA_DIR).as_posix()
        print(f"{relative_old}\n  -> {relative_new}")

        if args.apply:
            os.rename(extended_path(pdf), extended_path(destination))
            renames[relative_old] = relative_new

    if args.apply:
        save_map(path_map)
        print(f"Applied {len(candidates)} rename(s). Mapping: {MAP_PATH}")
    else:
        print("Dry run only. Re-run with --apply to rename these files.")


if __name__ == "__main__":
    main()
