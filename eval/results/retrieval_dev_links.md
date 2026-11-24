# Retrieval: links (dev split, 500 questions)

Commit `2444005`, 2026-11-24T18:30:32+00:00. Metrics over the top-K chunks.

Reranker cost: 30.5 ms per scored pair on my laptop CPU. Latency columns include reranker cache hits, so they understate the real cost.

| config | recall@2 | recall@5 | recall@10 | full@2 | full@5 | full@10 | rr | sent_recall@5 | context_words@10 | linked@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| best-no-links | 0.704 | 0.835 | 0.902 | 0.430 | 0.678 | 0.808 | 0.954 | 0.839 | 851 | 0.000 | 1674 |
| links-top3-d0.8 | 0.735 | 0.878 | 0.948 | 0.494 | 0.764 | 0.900 | 0.954 | 0.879 | 837 | 2.176 | 544 |
| links-top5-d0.5 | 0.722 | 0.870 | 0.941 | 0.466 | 0.748 | 0.886 | 0.954 | 0.872 | 839 | 1.412 | 553 |
| links-top5-d0.8 | 0.735 | 0.878 | 0.947 | 0.494 | 0.764 | 0.898 | 0.954 | 0.879 | 833 | 2.482 | 385 |
| links-top5-d1.0 | 0.745 | 0.879 | 0.947 | 0.516 | 0.766 | 0.900 | 0.952 | 0.880 | 829 | 3.036 | 383 |
| links-top10-d0.8 | 0.735 | 0.878 | 0.946 | 0.494 | 0.764 | 0.896 | 0.954 | 0.879 | 834 | 2.566 | 778 |

By question type:

| config | bridge full@5 | bridge full@10 | comparison full@5 | comparison full@10 |
|---|---|---|---|---|
| best-no-links | 0.613 | 0.760 | 0.940 | 1.000 |
| links-top3-d0.8 | 0.725 | 0.877 | 0.920 | 0.990 |
| links-top5-d0.5 | 0.700 | 0.860 | 0.940 | 0.990 |
| links-top5-d0.8 | 0.725 | 0.875 | 0.920 | 0.990 |
| links-top5-d1.0 | 0.728 | 0.877 | 0.920 | 0.990 |
| links-top10-d0.8 | 0.725 | 0.873 | 0.920 | 0.990 |
