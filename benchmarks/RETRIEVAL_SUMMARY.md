# ATLAS AI — Semantic Retrieval Benchmark

## Configuration

- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Embedding dimensions: 384
- Index: FAISS IndexFlatIP
- Synthetic passages: 20
- Evaluation queries: 15
- Retrieval cutoffs: 1, 3 and 5
- Execution: local CPU, offline
- Similarity threshold: none
- Dataset SHA-256: f574a09d2d8e795f9c6386d4a93378a34df7d937c116bb6cd638b7e0f263d157

## Results

| Metric | Top 1 | Top 3 | Top 5 |
|---|---:|---:|---:|
| Precision | 1.0000 | 0.4222 | 0.2667 |
| Recall | 0.8556 | 0.9778 | 1.0000 |
| MRR | 1.0000 | 1.0000 | 1.0000 |
| Hit Rate | 1.0000 | 1.0000 | 1.0000 |

All five predefined screening targets were achieved.

## Performance

- Model loading: 17.7254 seconds.
- Index construction: 0.1305 seconds.
- Mean query latency: 17.89 milliseconds.

## Interpretation

Every query retrieved a labelled relevant passage at rank one. All labelled relevant passages were retrieved within the first five results.

Lower precision at larger retrieval cutoffs reflects the limited number of labelled relevant passages per query.

## Limitations

- The corpus is small, synthetic and manually annotated.
- Relevance labels have not been independently reviewed.
- Every query has at least one relevant passage.
- No minimum similarity threshold was applied.
- The benchmark does not measure document ingestion, persistent index storage or API overhead.
- The exact embedding model revision and weight fingerprints were not recorded.
- Results do not establish retrieval performance on large or unfamiliar document collections.

The production document library and persistent vector index were not modified.

## Conclusion

The existing embedding engine and FAISS ranking infrastructure achieved all screening targets on the controlled dataset. No retrieval model replacement or ranking modification is currently justified by this experiment.