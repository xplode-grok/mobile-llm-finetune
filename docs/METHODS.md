# Methods: best known methods

Living record of which methods this pipeline uses, which are being scouted, which were tried on our evals, and which were rejected. One table per stage.

Columns: **method**, **what it is**, **evidence** (source link plus the headline number from the source abstract), **cost/requirements**, **mobile relevance**, **status**, **date reviewed**.

Status values: `in use`, `candidate`, `tried`, `rejected`. Headline numbers are quoted from the cited source; "not stated in abstract" means the abstract gives no single headline figure.

## In use

| stage | method | what it is | evidence | cost/requirements | mobile relevance | status | date reviewed |
|---|---|---|---|---|---|---|---|
| SFT/PEFT | LoRA ([arXiv 2106.09685](https://arxiv.org/abs/2106.09685)) | Freeze base weights, train low-rank adapters | "reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times"; on par or better than fine-tuning on RoBERTa, DeBERTa, GPT-2, GPT-3; no added inference latency | Fits bf16 LoRA of a ~2B model on 16 GB | Adapter merges into base, so the shipped model is unchanged in size and latency | in use | 2026-12-16 |
| SFT/PEFT | TRL SFTTrainer ([huggingface/trl](https://github.com/huggingface/trl)) | Supervised fine-tuning trainer with PEFT integration and checkpoint resume | Library; no benchmark number claimed here | PyTorch + CUDA | Training-side only | in use | 2026-12-16 |
| Export/runtime | GGUF Q4_K_M via llama.cpp ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)) | 4-bit K-quant GGUF served by llama.cpp on iOS and Android | Lumen design estimate: Qwen3.5-2B Q4_K_M about 1.28 GB (see recipe DESIGN.md) | llama.cpp checkout for conversion and quantization | One artifact for both platforms | in use | 2026-12-16 |

## Candidates (scouted, not yet benchmarked)

| stage | method | what it is | evidence | cost/requirements | mobile relevance | status | date reviewed |
|---|---|---|---|---|---|---|---|
| SFT/PEFT | QLoRA ([arXiv 2305.14314](https://arxiv.org/abs/2305.14314)) | LoRA on a frozen 4-bit NF4 base | "finetune a 65B parameter model on a single 48GB GPU while preserving full 16-bit finetuning task performance" | Lower VRAM than bf16 LoRA | Same merged model; Lumen design notes advise against QLoRA for Qwen3.5 hybrid layers, so test on the fallback model first | candidate | 2026-12-16 |
| Alignment | GRPO ([arXiv 2402.03300](https://arxiv.org/abs/2402.03300)) | PPO variant using group-relative advantages, no critic | Abstract: enhances mathematical reasoning while optimizing PPO memory usage; no separate headline number | Several generations per prompt | Improves parse/tool-call correctness without growing the model | candidate | 2026-12-16 |
| Alignment | DPO ([arXiv 2305.18290](https://arxiv.org/abs/2305.18290)) | Preference optimization as a classification loss | "as well as or better than existing methods"; exceeds PPO-based RLHF on sentiment control | Needs preference pairs; no sampling during training | Cheap alignment for style and restraint | candidate | 2026-12-16 |
| Distillation | On-policy distillation ([arXiv 2612.22025](https://arxiv.org/abs/2612.22025)) | Distill a teacher on the student's own turns between SFT and RL | Nanbeige4.3-3B "outperforms all ≤4B baselines by a wide margin" across 41 benchmarks | Teacher model plus student rollouts | Stronger small models at the same size | candidate | 2026-12-16 |
| Quantization/QAT | Grammar-sensitivity checks on quantized models ([arXiv 2612.17349](https://arxiv.org/abs/2612.17349)) | Measure grammar error rate, not only aggregate accuracy, per quantized build | At 4-bit, "Qwen degrades (+19.0%) while Llama improves (−12.8%)" | Eval-only cost | Catches quality loss in free-text app surfaces that accuracy hides | candidate | 2026-12-16 |

## Tried (with our eval results)

No runs yet. Nothing has been trained; the first entries will come from R1 and the methods bake-off.

| stage | method | eval setup | our result vs baseline | date |
|---|---|---|---|---|
| – | – | – | – | – |

## Rejected (and why)

| stage | method | why rejected | date |
|---|---|---|---|
| Base model | Gemma 4 E2B (Lumen design) | 5.1B total parameters with PLE; Q4 about 2.9 GB to load, over the size budget; different template | 2026-12 (Lumen design) |
| Base model | Llama 3.2 1B/3B (Lumen design) | Weaker Thai, older generation | 2026-12 (Lumen design) |
| Base model | Phi-4-mini 3.8B (Lumen design) | Too big for the RAM budget alongside the app | 2026-12 (Lumen design) |
| Base model | Gemma 3 (Lumen design) | No native tool calling | 2026-12 (Lumen design) |

## How this is updated

- **Intake.** Candidates come from external scouting digests and the daily research brief. Each is added under *Candidates* with its source link and the headline number from the source.
- **Bake-off.** Each promising candidate gets a small fixed-budget benchmark against the current baseline on the Lumen evals (see the standing track in [ROADMAP.md](ROADMAP.md)). The result goes under *Tried*.
- **Promotion rule.** Nothing moves to *In use* until it beats the current method on our own evals: the `mlf eval` harness run on the quantized exported artifact, compared on the same held-out split. Published evidence alone is not enough to switch.
- **Rejection.** Methods that lose on our evals, or that do not fit the mobile constraints (size, RAM, runtime support), move to *Rejected* with the reason.
