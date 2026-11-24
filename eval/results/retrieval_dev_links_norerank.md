# Retrieval: links_norerank (dev split, 500 questions)

Commit `2444005`, 2026-11-24T18:47:08+00:00. Metrics over the top-K chunks.

Reranker cost: 0.0 ms per scored pair on my laptop CPU. Latency columns include reranker cache hits, so they understate the real cost.

| config | recall@2 | recall@5 | recall@10 | full@2 | full@5 | full@10 | rr | sent_recall@5 | context_words@10 | linked@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| norerank-no-links | 0.715 | 0.855 | 0.911 | 0.460 | 0.720 | 0.826 | 0.942 | 0.857 | 878 | 0.000 | 289 |
| norerank+links | 0.779 | 0.899 | 0.952 | 0.594 | 0.810 | 0.910 | 0.940 | 0.899 | 854 | 3.092 | 69 |

By question type:

| config | bridge full@5 | bridge full@10 | comparison full@5 | comparison full@10 |
|---|---|---|---|---|
| norerank-no-links | 0.667 | 0.790 | 0.930 | 0.970 |
| norerank+links | 0.802 | 0.902 | 0.840 | 0.940 |
