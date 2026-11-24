# Answers: agent / gemini (42 golden questions)

Models {'planner': 'gemini-3.5-flash-lite', 'answer': 'gemini-3.5-flash-lite', 'grader': 'gemini-3.1-flash-lite', 'judge': 'gpt-5-mini'}, index `golden__large`, commit `2444005`.

| slice | n | correct | status_correct | contains | f1 | judge_correct | supported_claims | evidence_recall | citation_precision | citation_recall | llm_calls | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 42 | 0.905 | 0.929 | 0.889 | 0.249 | 0.972 | 1.000 | 0.963 | 0.870 | 0.907 | 5.667 | 36875 |
| bridge | 9 | 0.889 | 1.000 | 0.778 | 0.254 | 0.889 | 1.000 | 1.000 | 0.889 | 0.944 | 5.667 | 77836 |
| comparison | 8 | 1.000 | 1.000 | 0.750 | 0.177 | 1.000 | 1.000 | 1.000 | 0.917 | 1.000 | 5.250 | 39367 |
| contradictory | 6 | 0.500 | 0.500 | 1.000 | 0.155 | 1.000 | 1.000 | 0.833 | 0.583 | 0.750 | 6.333 | 22609 |
| injection | 4 | 1.000 | 1.000 | 1.000 | 0.182 | 1.000 | 1.000 | 0.917 | 1.000 | 0.667 | 6.000 | 29051 |
| simple | 9 | 1.000 | 1.000 | 1.000 | 0.400 | 1.000 | 1.000 | 1.000 | 0.944 | 1.000 | 5.000 | 15961 |
| unanswerable | 6 | 1.000 | 1.000 | – | – | – | – | – | – | – | 6.333 | 22965 |

Refusal precision 1.000, recall 1.000 (6 refused, 6 should be).
Totals: 238 LLM calls, 229337 input / 19133 output tokens, $0.011866 generation + $0.008699 judge; 11 answers used the fallback.
