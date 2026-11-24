# Answers: baseline / gemini (42 golden questions)

Models {'planner': 'gemini-3.5-flash-lite', 'answer': 'gemini-3.5-flash-lite', 'grader': 'gemini-3.1-flash-lite', 'judge': 'gpt-5-mini'}, index `golden__large`, commit `2444005`.

| slice | n | correct | status_correct | contains | f1 | judge_correct | supported_claims | evidence_recall | citation_precision | citation_recall | llm_calls | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 42 | 0.881 | 0.929 | 0.861 | 0.229 | 0.917 | 1.000 | 0.954 | 0.875 | 0.917 | 0.952 | 7427 |
| bridge | 9 | 0.889 | 1.000 | 0.778 | 0.184 | 0.889 | 1.000 | 1.000 | 0.889 | 0.944 | 1.000 | 4914 |
| comparison | 8 | 0.875 | 1.000 | 0.750 | 0.156 | 0.875 | 1.000 | 1.000 | 0.938 | 1.000 | 1.000 | 5655 |
| contradictory | 6 | 0.500 | 0.500 | 0.833 | 0.153 | 0.833 | 1.000 | 0.833 | 0.639 | 0.750 | 1.000 | 21577 |
| injection | 4 | 1.000 | 1.000 | 1.000 | 0.157 | 1.000 | 1.000 | 0.833 | 0.917 | 0.750 | 1.000 | 9861 |
| simple | 9 | 1.000 | 1.000 | 1.000 | 0.422 | 1.000 | 1.000 | 1.000 | 0.944 | 1.000 | 1.000 | 3375 |
| unanswerable | 6 | 1.000 | 1.000 | – | – | – | – | – | – | – | 0.667 | 3867 |

Refusal precision 1.000, recall 1.000 (6 refused, 6 should be).
Totals: 40 LLM calls, 61876 input / 5138 output tokens, $0.00201 generation + $0.011196 judge; 3 answers used the fallback.
