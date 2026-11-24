# Retrieval: links_final (test split, 500 questions)

Commit `2444005`, 2026-11-24T18:43:44+00:00. Metrics over the top-K chunks.

Reranker cost: 25.2 ms per scored pair on my laptop CPU. Latency columns include reranker cache hits, so they understate the real cost.

| config | recall@2 | recall@5 | recall@10 | full@2 | full@5 | full@10 | rr | sent_recall@5 | context_words@10 | linked@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| best-no-links | 0.702 | 0.829 | 0.901 | 0.438 | 0.680 | 0.806 | 0.951 | 0.834 | 854 | 0.000 | 978 |
| best+links | 0.736 | 0.879 | 0.957 | 0.504 | 0.776 | 0.918 | 0.952 | 0.882 | 838 | 2.024 | 508 |

By question type:

| config | bridge full@5 | bridge full@10 | comparison full@5 | comparison full@10 |
|---|---|---|---|---|
| best-no-links | 0.625 | 0.770 | 0.924 | 0.967 |
| best+links | 0.748 | 0.907 | 0.902 | 0.967 |
