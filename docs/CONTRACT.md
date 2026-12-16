# App contract for the Lumen accountant artifact

Status: current contract as confirmed by App Builder on 2026-12-16. The manifest format is **pending App Builder confirmation**.

## Current contract (the Lumen kit)

| item | value |
|---|---|
| Tool-call format | Qwen3.5 XML tool calls |
| Thinking | `enable_thinking=false` |
| Tools | 12 tools in `recipes/lumen-accountant/schema/tools.json` |
| Serving | llama-server, `n_ctx` 8192, temperature 0 |
| Default artifact | `qwen3_5-2b-acct-Q4_K_M.gguf` |

The recipe records these in `contract:` in `recipes/lumen-accountant/recipe.yaml`. The kit does not version its schema or tools yet, so `schema_version` and `tools_version` are `null` until App Builder pins versions.

## model-manifest.json

`mlf export` writes, next to the GGUF files:

- `model-manifest.json` for the default artifact (`Q4_K_M`)
- `<stem>-<quant>.model-manifest.json` for every exported quant

Fields:

| field | meaning |
|---|---|
| `manifest_format`, `manifest_format_version` | `model-manifest`, `1` |
| `format_status` | `pending App Builder confirmation` |
| `artifact.filename`, `artifact.sha256`, `artifact.size_bytes`, `artifact.quant`, `artifact.format` | the GGUF file |
| `base_model` | base model id |
| `chat_template_id`, `chat_template_kwargs` | template used for training and imatrix rendering |
| `tool_call_format`, `tools_file` | contract tool format and tools file |
| `schema_version`, `tools_version` | contract versions (`null` until pinned) |
| `tool_schema_version` | same value as `tools_version` (kept for the earlier field name) |
| `context_length` | serving context (8192) |
| `recommended_sampling` | `{"temperature": 0}` |
| `recipe_git_sha`, `recipe_git_dirty` | commit of the recipe checkout, and whether tracked files had changes |
| `created_utc` | write time |
| `gguf_metadata_versions` | note that the version keys are not embedded in the GGUF |

## GGUF metadata

The version keys are **not** written into GGUF metadata. Checked against llama.cpp master `3f4c934` (2026-12-16):

- `convert_hf_to_gguf.py --metadata` takes an authorship override file and only applies known keys (`general.name`, `general.version`, licence, sampling defaults, and similar). Unknown keys are ignored.
- `gguf_set_metadata.py` only changes the value of a key that already exists.
- `gguf_new_metadata.py` rewrites a file but exposes only known keys on its command line.

Adding custom keys such as `lumen.schema_version` is possible with the `gguf-py` library by rewriting the file, but no llama.cpp command-line tool does it. If App Builder wants the versions inside the GGUF, add a small `gguf-py` rewrite step after quantization.

## Pending: v5 generative-UI layout output

The app is expected to end assistant turns with a layout `{surface, headline, blocks[]}` built from 14 block types, with numbers only as binding ids such as `{goal.dining.projected}`. This is not settled. App Builder will pin it in `contract/layout.schema.json`, `contract/tools.json`, `contract/MODEL.md` and `contract/examples.jsonl`.

Placeholder in this repo: `datagen.verify.layout` in the recipe, **off by default**. When enabled, the final assistant turn is checked if it carries a layout object (recognised only by the `surface`, `headline`, `blocks` keys) or if its skill is listed in `layout.skills`:

- envelope sanity (`blocks` is a list) and JSON-schema validation against `layout.schema`, once that file exists;
- no literal amounts: numeric JSON values and any digit outside a binding id are rejected (strict placeholder rule; refine once the contract is pinned).

Block types are not hard-coded; they will come from the pinned schema.
