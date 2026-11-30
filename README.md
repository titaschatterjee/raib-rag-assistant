# raib-rag-assistant
RAG assistant over UK rail accident (RAIB) reports: hybrid search, Ragas evaluation, and an agent that calls a weather-disruption model.

## Status
Stage 1 (ingestion) complete: 19 RAIB reports → 1,747 chunks with section paths,
paragraph numbers, pages and metadata (`download_raib.py`, `chunk_reports.py`).

## Known limitations
- Knockmore (2013) and Landslips (2014): paragraph numbering not detected after
  paragraph 5; text is fully chunked, citations use section and page.
- Older reports leave lone page numbers in the text (minor noise).
- Chunk sizes are estimated (chars ÷ 4); to be checked with the embedding model's tokenizer.

