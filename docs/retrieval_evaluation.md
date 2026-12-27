# Retrieval Evaluation Report

## Objective

Compare dense, sparse and hybrid retrieval strategies for an insurance policy knowledge assistant.

## Corpus and Evaluation Dataset

- 4 synthetic insurance documents
- 12 PDF pages
- 36 clause-aware chunks
- 40 evaluation questions
- 4 answerable development questions evaluated
- 30 answerable held-out test questions evaluated

## Retrieval Architecture

- Dense: all-MiniLM-L6-v2, normalized 384-dimensional embeddings and FAISS IndexFlatIP.
- Sparse: BM25Okapi.
- Hybrid: Reciprocal Rank Fusion with equal retriever contributions.
- Candidate K: 20.
- RRF constant: 60.
- Selected final K: 3.

## Development Results at K=3

| Strategy | Hit | Precision | Recall | MRR | Complete Coverage |
|---|---:|---:|---:|---:|---:|
| Dense | 1.0000 | 0.4167 | 1.0000 | 0.8750 | 1.0000 |
| Sparse | 1.0000 | 0.4167 | 1.0000 | 1.0000 | 1.0000 |
| Hybrid | 1.0000 | 0.4167 | 1.0000 | 1.0000 | 1.0000 |

## Held-out Test Results at K=3

| Strategy | Hit | Precision | Recall | MRR | Complete Coverage |
|---|---:|---:|---:|---:|---:|
| Dense | 0.9667 | 0.3556 | 0.9222 | 0.9667 | 0.8667 |
| Sparse | 1.0000 | 0.4000 | 0.9833 | 0.9833 | 0.9667 |
| Hybrid | 1.0000 | 0.3778 | 0.9500 | 0.9611 | 0.9000 |

## Failure Analysis

| Question ID | Dense | Sparse | Hybrid |
|---|---|---|---|
| Q005 | Incomplete | Complete | Incomplete |
| Q019 | Incomplete | Complete | Complete |
| Q028 | Incomplete | Complete | Incomplete |
| Q033 | Incomplete | Incomplete | Incomplete |

Q033 highlights a multi-clause retrieval challenge involving endorsement coverage and effective-date conditions.

## Conclusions

- BM25 achieved the highest observed retrieval performance on the held-out dataset.
- Hybrid retrieval did not consistently outperform individual retrieval strategies.
- K=3 provided a reasonable balance between evidence coverage and context size.
- Hybrid retrieval remains the application default for architectural learning, with configurable retrieval strategies.

## Limitations

- Small synthetic corpus and evaluation dataset.
- Potential lexical overlap between documents and evaluation questions.
- General-purpose embedding model.
- RRF parameters have not been optimized.
- Unanswerable and clarification questions are excluded from standard retrieval metrics.
- Retrieval metrics do not establish answer correctness or production reliability.

## Future Improvements

- Expand evaluation data with realistic paraphrased queries.
- Experiment with weighted RRF.
- Evaluate cross-encoder reranking.
- Implement query decomposition and corrective retrieval.
- Validate improvements using fresh held-out evaluation data.