# Answers: baseline / gemini (42 golden questions)

Models {'planner': 'gemini-3.5-flash-lite', 'answer': 'gemini-3.5-flash-lite', 'grader': 'gemini-3.1-flash-lite', 'judge': 'gpt-5-mini'}, index `golden__large`, commit `2444005`.

| slice | n | correct | status_correct | contains | f1 | judge_correct | supported_claims | evidence_recall | citation_precision | citation_recall | llm_calls | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 42 | 0.929 | 0.952 | 0.861 | 0.227 | 0.944 | 0.987 | 0.968 | 0.865 | 0.935 | 1.000 | 8406 |
| bridge | 9 | 0.889 | 1.000 | 0.778 | 0.196 | 0.889 | 1.000 | 1.000 | 0.889 | 0.944 | 1.000 | 14581 |
| comparison | 8 | 1.000 | 1.000 | 0.750 | 0.184 | 1.000 | 1.000 | 1.000 | 0.958 | 1.000 | 1.000 | 6225 |
| contradictory | 6 | 0.833 | 0.833 | 1.000 | 0.084 | 0.833 | 1.000 | 0.917 | 0.694 | 0.917 | 1.000 | 6498 |
| injection | 4 | 1.000 | 1.000 | 1.000 | 0.173 | 1.000 | 1.000 | 0.833 | 0.917 | 0.667 | 1.000 | 7025 |
| simple | 9 | 1.000 | 1.000 | 0.889 | 0.414 | 1.000 | 1.000 | 1.000 | 0.944 | 1.000 | 1.000 | 4676 |
| unanswerable | 6 | 0.833 | 0.833 | – | – | – | 0.500 | – | 0.000 | – | 1.000 | 10478 |

Refusal precision 1.000, recall 0.833 (5 refused, 6 should be).
Totals: 42 LLM calls, 66189 input / 5252 output tokens, $0.001771 generation + $0.011168 judge; 3 answers used the fallback.
