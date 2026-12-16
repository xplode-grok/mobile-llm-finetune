"""Assistant-only loss masking for ChatML-style templates.

Loss covers every assistant turn (including intermediate tool-call turns) and excludes the empty
`<think>\n\n</think>\n\n` block that the generation prompt already emits at inference.
Over-length examples are dropped, never truncated, so a target is never cut mid-JSON.
Ported from the Lumen kit's train_sft.py and kept free of heavy imports so it is unit-testable on CPU.
"""
from __future__ import annotations

import re

ASSIST_OPEN = "<|im_start|>assistant\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"
END = "<|im_end|>"


def assistant_spans(text: str) -> list[tuple[int, int]]:
    """Char spans to train on: assistant content (after the empty think block) through <|im_end|>."""
    spans = []
    for m in re.finditer(re.escape(ASSIST_OPEN), text):
        start = m.end()
        if text.startswith(EMPTY_THINK, start):
            start += len(EMPTY_THINK)
        end = text.find(END, start)
        if end == -1:
            continue
        spans.append((start, end + len(END)))
    return spans


def encode(ex: dict, tok, max_len: int, template_kwargs: dict | None = None) -> dict | None:
    kw = {"enable_thinking": False, **(template_kwargs or {})}
    text = tok.apply_chat_template(ex["messages"], tools=ex.get("tools"), tokenize=False, **kw)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    spans = assistant_spans(text)
    labels = [tid if any(s <= a < e for s, e in spans) else -100
              for tid, (a, b) in zip(enc["input_ids"], enc["offset_mapping"])]
    if len(enc["input_ids"]) > max_len:
        return None
    return {"input_ids": enc["input_ids"], "labels": labels, "attention_mask": [1] * len(enc["input_ids"])}


class LabelCollator:
    """Pad pre-masked examples; labels are padded with -100."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"], dtype=torch.long)
            lab[i, :L] = torch.tensor(b["labels"], dtype=torch.long)
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
