# Zero-shot baseline (untuned)

Model: unsloth Qwen3.5-0.8B Q4_K_M via llama-server b12992 (CPU) with `--jinja` and thinking off. Data: `data/sample/test.jsonl` (170 examples, 264 scored turns).
Purpose: prove the predict → eval path works end to end through llama.cpp's own tool-call parser, and set a floor.
Before shipping, re-run with the fine-tuned 2B.

| skill | metric | base 0.8B |
|---|---|---|
| parse | json_valid / field P / field R / txn_exact | 0.85 / 0.37 / 0.47 / 0.00 |
| categorize | json_valid (shape) / category_acc | 0.10 / 0.02 |
| tools | tool_call_valid / sql_executes / name match | 0.83 / 0.50 / 0.83 |
| tax | citation_present / refusal_correct | 0.00 / 0.00 |
| nudge | numbers_grounded / within_length | 0.60 / 0.90 |
| onboarding | next_field_acc / updates_exact | 0.32 / 0.16 |

Full report: `eval_base_qwen3_5-0.8b_q4km.json`. Raw predictions: `preds_base_qwen3_5-0.8b.jsonl`.
