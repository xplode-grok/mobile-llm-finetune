# Model card: Lumen accountant v0

| field | value |
|---|---|
| Model | Lumen on-device personal accountant |
| Status | **not yet trained** |
| Base model | Qwen/Qwen3.5-2B (fallback Qwen/Qwen3-1.7B) |
| Method | bf16 LoRA SFT (r=32, alpha=32), assistant-only loss |
| Training data | synthetic, seeded generator (`gen/`), six skills: parse, categorize, tools, tax, nudge, onboarding |
| Export | GGUF Q4_K_M via llama.cpp (about 1.3 GB); Q8_0 as reference |
| Runtime | llama.cpp on iOS (Metal) and Android (CPU / Vulkan / OpenCL) |
| Languages | English, Thai (German formats for parsing) |
| License | Apache-2.0 (base model Apache-2.0) |

## Intended use

Structured extraction from bank alerts and statements, merchant categorization, tool selection over a local SQLite ledger, cited tax explanations from a rules pack, short nudges, and tax-profile onboarding. The model learns skills, not facts; arithmetic runs in code.

## Out of scope

Financial or tax advice beyond the installed rules pack, sending data off device, and any write action without user confirmation.

## Evaluation

Evaluated on the quantized exported artifact with `mlf eval`, against the few-shot base model on the held-out test split.

| metric | few-shot base (Q4_K_M) | Lumen v0 Q8_0 | Lumen v0 Q4_K_M |
|---|---|---|---|
| JSON validity | not yet trained | not yet trained | not yet trained |
| field accuracy | not yet trained | not yet trained | not yet trained |
| tool-call accuracy | not yet trained | not yet trained | not yet trained |
| grammar checks (free text) | not yet trained | not yet trained | not yet trained |
| tokens-to-answer | not yet trained | not yet trained | not yet trained |

Reference point from the earlier kit: zero-shot Qwen3.5-0.8B Q4_K_M on the sample test split, see [reports/README.md](reports/README.md).

## On-device performance

| device | TTFT | tok/s | peak RSS |
|---|---|---|---|
| – | not yet measured | not yet measured | not yet measured |

## Limitations

- Synthetic data only; real-world alert formats may differ from the generated templates.
- Not yet trained or evaluated.
- Known limitation: the few-shot baseline is evaluated without tool trajectories (few-shot examples do not include tool-call turns), which is accepted for v0. Tool-call metrics for the few-shot base may understate what few-shot prompting could reach.
- Current app contract: Qwen3.5 XML tool calls, `enable_thinking=false`, 12 tools (`schema/tools.json`), served at n_ctx 8192 with temperature 0. Default artifact `qwen3_5-2b-acct-Q4_K_M.gguf`.
- A v5 generative-UI layout output is a pending target; see ROADMAP, "R1 data target: v5 layout output (pending contract)".
