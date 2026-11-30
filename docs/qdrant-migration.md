# Migrate the vector index to Qdrant

The API now uses a persistent Qdrant service instead of loading the complete LlamaIndex JSON vector store into application memory. Qdrant stores dense vectors on disk (while still using RAM for indexing and caching). The migration command streams the existing vectors and docstore through disk-backed staging, preserves the generated embeddings, and does not call the embedding API.

## Migrate the existing index

1. Keep the existing `storage/vector_index` directory in place. Ensure the host has enough free disk space for the Qdrant data and the temporary SQLite staging file.
2. Start the Qdrant service and wait for its health endpoint to respond:

   ```powershell
   docker compose up -d qdrant
   docker compose ps
   Invoke-WebRequest http://localhost:6333/healthz
   ```

3. Run the one-time importer:

   ```powershell
   docker compose run --rm app python -m app.migrate_vector_index
   ```

   The importer writes to a staging collection, prints progress, verifies vector/docstore and Qdrant point counts, checks that a stored node can be retrieved, then atomically switches the active alias. It leaves the legacy JSON index unchanged. If an import is interrupted after points have been written, resume it with:

   ```powershell
   docker compose run --rm app python -m app.migrate_vector_index --resume
   ```

   Do not use `--resume` for an unrelated or previously populated collection.

4. Start the API and check readiness:

   ```powershell
   docker compose up -d --build app
   docker compose logs -f app
   ```

   The API health endpoint is `http://localhost:8000/health`. The Qdrant data persists in the `qdrant_storage` Docker volume; the legacy index remains under `storage/vector_index`.

## Configuration and operations

- `PAK_RIGHTS_QDRANT_URL` defaults to `http://localhost:6333`; Compose sets it to `http://qdrant:6333` for the app container.
- `PAK_RIGHTS_QDRANT_COLLECTION` defaults to `pak_rights`.
- `PAK_RIGHTS_VECTOR_SIZE` defaults to `4096`, matching the current saved embeddings. Change it only when migrating/building an index created with a different embedding dimension.
- The Qdrant collection uses cosine similarity and on-disk vectors.
- Incremental ingestion records fingerprints in `storage/ingestion_manifest.json` and updates Qdrant by source path. `python -m app.ingestion --incremental ...` requires the Qdrant collection to exist.
- `python -m app.ingestion --reset` removes the active Qdrant collection and its source manifest; it does not delete the legacy JSON index or source PDFs. Run `python -m app.ingestion --full-rebuild` before restarting the API after a reset. The API intentionally refuses to load a legacy JSON index automatically.
- Keep the legacy directory until Qdrant results have been checked. To roll back, stop the new app and redeploy the previous app version that loads the JSON index; do not remove the Qdrant or legacy storage while evaluating.
