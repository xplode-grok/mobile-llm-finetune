# On-device personal accountant: design

The model is a small, local **skill engine**. It turns messy text into structured data, chooses tools, and writes short grounded prose. It does not store facts. Your data lives in SQLite. Tax law lives in a signed, versioned rules pack. All arithmetic runs in code.

```
 bank SMS / push ─┐                                   ┌─────────── rules pack (signed JSON, per jurisdiction/year)
 PDF / CSV import ┼─► ingest ─► LLM:parse ─► validate ─► SQLite ledger ◄── LLM:categorize (unknown merchants only)
 iOS Shortcut     ┘            (grammar-     (code)        │    ▲
                                constrained)               ▼    │ tools (code): SQL, stats, budgets, recurring,
                               code signals ─► LLM:nudge ─► notification     calculate, rules search, tax engine
                               user chat ─────► LLM:assistant loop (tool calls) ─► answer with citations
                               onboarding ────► LLM:interview (update_tax_profile / ask_user)
```

## 1. Ingest

**Android**: `NotificationListenerService`. The user grants Notification access once. Filter by an allowlist of bank package names and SMS-app packages. Hand `(package, title, text, postTime)` to a `WorkManager` job, which calls the model. Play policy allows only the default SMS handler to hold `READ_SMS`, so we do not use it. The notification listener sees bank SMS and bank-app pushes that arrive as notifications. Run inference in a foreground service only for bulk imports. Single alerts take under 1 s of decode.

**iOS**: no app can read Messages. Use a **Shortcuts personal automation**: *Message* → *Sender is* (bank short codes) / *Message contains* → **Run Immediately** → our App Intent `IngestBankMessageIntent(text:, sender:, receivedAt:)`. In `perform()`, the intent either queues the text in the App Group container or runs the parse inline, since short alerts fit the background budget. A share-sheet extension and a document picker handle PDF/CSV. PDF text comes from PDFKit (`PDFDocument.string`), with Vision OCR as a fallback for scanned pages. Onboarding includes a one-tap "Install automation" link (an iCloud shortcut link), plus a guide for adding sender filters.

**Dedupe and reconcile**: alerts arrive first as `pending` and statements later as `posted`. Code matches them on `(account, amount, currency, date ±3d, normalized merchant)` and upgrades status instead of inserting a duplicate. `dedupe_key` is unique.

**Validation** runs in code after every parse. The JSON schema is `schema/transaction.schema.json`. Code also checks that every number in the output appears in the source text after separator normalization (this catches hallucinated digits), and it re-derives the date from the raw text with per-bank date formats when a format is known. Any failure lands in a review inbox and is never silently dropped.

## 2. Local store

SQLite (`schema/ledger.sql`). Amounts are signed integer minor units. `amount_home_minor` is converted at ingest by code using a cached FX table. The views `v_spending` and `v_income` encode the sign and transfer-exclusion rules once, so model-written SQL stays simple. The tool layer formats any `*_minor` result column as display money (`฿12,345.00`), so the model never divides by 100. The database is encrypted with SQLCipher (or Data Protection / Android Keystore-wrapped keys) and excluded from cloud backup.

## 3. Rules pack

The format is defined in `schema/rules_pack.schema.json`, with an example in `rules_pack.example.json`. Each pack covers one jurisdiction and one tax year. It is versioned, Ed25519-signed, and downloaded over plain HTTPS: the request reveals only the jurisdiction, never user data. A pack contains:

- `profile_schema`: the onboarding fields, with priority and `ask_if`. This drives the interview, so the model needs no country-specific order baked in.
- `rules[]`: each rule has a stable `id`, `text` (plain language for the model and the user), `source_id`/`section`, `applies_if` (profile predicates), and `compute` (machine parameters for the **code** tax engine: caps, % of income, combined caps, multipliers, deadlines).
- Search: the app builds a BM25 index over `title + text + tags` at install time. `search_rules` returns the top-k snippets. Packs are small (hundreds of rules), so BM25 is enough. An embedding index is optional later.

The tax engine (code) evaluates `compute` against ledger aggregates. It produces `used / limit / remaining / est_saving_if_maxed` per rule, which `get_tax_aggregates` returns. The model then explains those numbers and cites `[rule-id]`. If a law changes, ship a new pack. No retraining is needed.

## 4. Tools

Schema in `schema/tools.json` (OpenAI function format; the chat template renders it natively).

| tool | purpose |
|---|---|
| `query_ledger(sql)` | one read-only SELECT. Run with `PRAGMA query_only=ON`, an authorizer callback denying writes/ATTACH, a 200 ms timeout and a 200-row cap. |
| `get_spending_summary(period, group_by?, category?, compare_to?)` | precomputed totals, deltas, percentages |
| `get_budget_status(period?, category?)` | limit / spent / projected |
| `list_recurring(status?)` | subscription detector output |
| `calculate(expression)` | decimal arithmetic: the only place math happens for ad-hoc questions |
| `search_rules(query, tags?, top_k?)` | BM25 over the installed pack |
| `get_tax_profile()`, `get_tax_aggregates(tax_year)` | profile and code-computed tax headroom |
| `update_transaction_category`, `set_budget` | the only write tools, both confirmed in the UI with undo |
| `update_tax_profile(updates)`, `ask_user(field, question, options?)` | onboarding only. `ask_user`'s result is the user's answer. |

Tool subsets per surface keep prompts short. Chat uses the 10 assistant tools. Onboarding uses only `update_tax_profile` and `ask_user`. Parse, categorize and nudge use none and are plain JSON or text.

## 5. Inference loop (app side)

```
prefix = render(system + tools)                      # cached: llama.cpp state save/restore per surface
loop up to 4 steps:
    out = generate(prefix + history, temp=0.2 chat / 0 structured, stop=<|im_end|>)
    content, calls = parse_tool_calls(out, tools)     # same logic as eval/toolcall.py
    if not calls: return content (after numeric-grounding check)
    for c in calls: validate args vs schema -> execute in code -> append <tool_response>
```

- **Thinking off.** Qwen3.5 small models default to non-thinking. Training and inference both use `enable_thinking=False`, so the template emits an empty `<think></think>`.
- **Structured surfaces** (parse, categorize): pass the JSON schema as a llama.cpp grammar (`json_schema` → GBNF), which guarantees parseable output. The fine-tune makes the *content* right and the grammar makes the *syntax* right.
- **Grounding guard**: before showing any model prose, check that every money-like number also appears in the tool results or the signal (`eval.eval.nums`). On failure, fall back to a templated answer built from the tool output.
- **Prompt cache**: system + tool block is ~1.7k tokens for chat. Keep a KV/state snapshot per surface, so per-turn prefill is only the new messages. Qwen3.5's 3:1 DeltaNet:attention layout keeps the KV cache tiny (~12 MB per 1k tokens for 2B).
- **Nudges** are generated by code: budget breach, pace projection, spike vs rolling average, subscription creep or new recurring charge, large transaction, low-balance projection. Rate limit is ≤1 per category per day with quiet hours. The model only phrases the alert.

## 6. Base model

Checked Dec 2026 (sources: Unsloth Qwen3.5 docs, LlamaBarn catalog, Gemma 4 docs, distil labs tool-calling comparison, small-model tool-calling benchmarks).

**Primary: Qwen3.5-2B** (Mar 2026, Apache-2.0, 262k ctx, 201 languages, native tool calling, non-thinking by default).
- Strong multilingual coverage, including Thai, which matters for Thai SMS and Thai chat. Tool-calling quality is among the best at this size. The same family scales: 0.8B for low-end phones, 4B for flagship/iPad.
- Hybrid Gated-DeltaNet (18 layers) + full attention (6 layers): KV cache ≈ 12 MB/1k tokens, so long statement imports stay cheap.
- Support: llama.cpp (`convert_hf_to_gguf.py` registers `Qwen3_5ForCausalLM`), MLX-LM ≥ 0.30.7 (`qwen3_5`), Unsloth (bf16 LoRA ≈ 5 GB VRAM). Unsloth advises **against QLoRA** for Qwen3.5, so we train in bf16 LoRA.
- Shipping quant **Q4_K_M** with an imatrix calibrated on our own synthetic prompts. GGUF ≈ 1.28 GB. Expected resident RAM ≈ 1.6–1.9 GB at 8k context (weights mmapped + ~0.1 GB KV + DeltaNet state + compute buffers). Target devices: iPhone 15 Pro+ (8 GB) and Android with ≥ 8 GB. Q8_0 (2.0 GB) is the eval reference.
- Risk: the hybrid architecture is newer, so mobile GPU backends (Metal is fine; Vulkan/OpenCL on Adreno/Mali) can lag on the DeltaNet ops. Benchmark CPU vs GPU per device class.

**Fallback: Qwen3-1.7B** (dense transformer, Hermes-style JSON `<tool_call>`, mature everywhere including ExecuTorch/QNN). Q4_K_M ≈ 1.1 GB, RAM ≈ 1.4–1.7 GB at 8k (KV ~ 112 MB/1k tokens at fp16, so use q8_0 KV for long imports). Same ChatML family, so the **same dataset** works unchanged: examples store OpenAI-style messages, and each tokenizer's own template renders them. `eval/test_roundtrip.py` proves both formats round-trip.

Considered and rejected:
- **Gemma 4 E2B**: good on-device numbers and native function calling, but 5.1B total parameters with PLE (Q4 ≈ 2.9 GB to load in llama.cpp) and a different template.
- **Llama 3.2 1B/3B**: tunable, but weaker Thai and older.
- **Phi-4-mini 3.8B**: too big for the RAM budget alongside the app.
- **Gemma 3**: no native tool calling.

## 7. Training data

Everything is synthetic and seeded (`gen/`). Real statements are never requested or used. The model learns **skills, not facts**:

| skill | input → target | notable variety / edge cases |
|---|---|---|
| parse | alert / PDF text / CSV → `{"transactions":[...]}` | 10 fictional banks (+2 held out for test only), TH/EN/DE alert templates, Buddhist-Era dates, `received_at` for year-less dates, 9 currencies incl. 0-decimal JPY/VND, de-DE number format, pending/declined/reversed, refunds, FX with inline fee or separate FX-fee line, installments k/N, split payments (card + wallet → 2 txns), CR / parentheses / negative credits, OCR noise on PDFs, truncated SMS, OTP/promo/security/info → `ignored` |
| categorize | descriptor list → clean merchant + category | 64 merchants with descriptor variants, OCR noise, payment-processor descriptors → `needs_review`, in-context user rules (EN/TH) override defaults |
| tools | question → tool calls → tool results → answer | SQL over views, stats/budget/recurring tools, two-step lookup + `calculate`, find-then-update, set budget, restraint (no tool for chit-chat, refuse delete/send-off-device), EN/TH |
| nudge | code signal JSON → ≤N-char nudge | 7 signal types × 4 tones, EN/TH, numbers copied verbatim |
| tax | aggregates + retrieved rules → cited explanation | **counterfactual rule values** (randomized per example, real and fictional jurisdiction codes) so the model must read the pack; distractor snippets; ~20% unanswerable → explicit "no rule covers this, won't guess" with zero citations |
| onboarding | schema + profile + last answer → `update_tax_profile` + `ask_user(next)` | pack-defined priority/`ask_if` randomized per example, volunteered extra info, unclear answers → targeted re-ask, completion turn |

Loss is on assistant turns only, including every intermediate tool-call turn.

## 8. Assumptions

1. Target is mid/high-end phones (≥ 6 GB RAM, 2023+). A 0.8B build of the same pipeline covers low-end devices.
2. Home currency and FX conversion happen in code at ingest. The model copies amounts and never converts.
3. Dates: the model normalizes to ISO, including the Buddhist Era → Gregorian mapping, and code re-validates against the raw text. Year-less dates take the year from the notification's `received_at`.
4. The rules pack, its content and its signing are a separate pipeline (human-curated per jurisdiction). Synthetic training rules use counterfactual numbers and must never be shipped as advice.
5. Alerts without an explicit account default to the sender's account mapping in code. The model reports only what the text says.
6. One shared model serves all six skills (one GGUF, ~1.3 GB), not six adapters. Per-skill LoRA hot-swap via llama.cpp `--lora` stays an option if one skill regresses.
7. Languages covered now are EN and TH (DE formatting for parsing). Adding a language means adding alert templates and question phrasings in `gen/`.
8. Prose variety (nudges, answers) is template-based in this generator. Before a production run, paraphrase-augment those targets with a larger teacher LLM on the *synthetic* signals, then re-filter with the same grounding/length checks the eval uses (`eval.eval.nums`, `within_length`).
