import pytest

from pipeline.align import DPOAligner, GRPOAligner, verifier_reward
from pipeline.align.base import AlignConfig
from pipeline.eval.metrics import approx_tokens, compare, generic_metrics, grammar_issues, is_json
from pipeline.eval.run import build_cases, few_shot_prefix, with_few_shot
from pipeline.export.stubs import LiteRTExporter, MLXExporter
from pipeline.sft.masking import assistant_spans, encode


def test_masking_spans_cover_every_assistant_turn_without_think_block():
    text = ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\nA1<|im_end|>\n<|im_start|>tool\nT<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\nA2<|im_end|>\n")
    spans = assistant_spans(text)
    got = [text[a:b] for a, b in spans]
    assert got == ["A1<|im_end|>", "A2<|im_end|>"]


class FakeTok:
    def apply_chat_template(self, messages, tools=None, tokenize=False, **kw):
        s = ""
        for m in messages:
            body = m.get("content") or ""
            if m["role"] == "assistant":
                body = "<think>\n\n</think>\n\n" + body
            s += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        return s

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_encode_masks_prompt_and_drops_overlength():
    ex = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    e = encode(ex, FakeTok(), 10_000)
    text = FakeTok().apply_chat_template(ex["messages"])
    supervised = "".join(chr(i) for i, l in zip(e["input_ids"], e["labels"]) if l != -100)
    assert supervised == "yo<|im_end|>"
    assert len(e["input_ids"]) == len(text)
    assert encode(ex, FakeTok(), 5) is None


def test_generic_metrics():
    assert is_json('{"a": 1}') and not is_json("{a")
    assert grammar_issues("You spent 5 of 10. Review it.") == []
    assert "repeated_word" in grammar_issues("You you spent 5.")
    assert "space_before_punct" in grammar_issues("Hello , world")
    assert "unbalanced_brackets" in grammar_issues("See (details")
    assert approx_tokens("abc def.") >= 3
    cases = [{"id": "1", "turn": 2, "skill": "parse"}, {"id": "2", "turn": 2, "skill": "nudge"}]
    preds = {("1", 2): {"content": '{"transactions":[]}', "completion_tokens": 7},
             ("2", 2): {"content": "Go go save.", "completion_tokens": None}}
    m = generic_metrics(cases, preds, ["parse"])
    assert m["parse"]["json_valid"]["mean"] == 1.0
    assert m["parse"]["tokens_to_answer"]["mean"] == 7
    assert m["nudge"]["grammar_clean"]["mean"] == 0.0
    d = compare({"parse": {"json_valid": {"mean": 1.0}}}, {"parse": {"json_valid": {"mean": 0.5}}})
    assert d["parse"]["json_valid"]["delta"] == 0.5


def test_cases_and_few_shot():
    rows = [{"id": "a", "skill": "parse", "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                                                        {"role": "assistant", "content": "A"}]},
            {"id": "b", "skill": "tools", "messages": [{"role": "user", "content": "Q"},
                                                        {"role": "assistant", "content": "", "tool_calls": [{"x": 1}]}]}]
    cases = build_cases(rows)
    assert [(c["id"], c["turn"]) for c in cases] == [("a", 2), ("b", 1)]
    shots = few_shot_prefix(rows, "parse", 3)
    assert [m["role"] for m in shots] == ["user", "assistant"]
    assert few_shot_prefix(rows, "tools", 3) == []  # tool trajectories are not used as shots
    assert [m["content"] for m in with_few_shot(cases[0], shots)] == ["S", "U", "A", "U"]


def test_align_and_export_stubs(tmp_path):
    cfg = AlignConfig(method="grpo", base_model="m", adapter_dir=tmp_path, train_file=tmp_path, output_dir=tmp_path)
    with pytest.raises(NotImplementedError):
        GRPOAligner([lambda p, c, g: 1.0]).run(cfg)
    with pytest.raises(ValueError):
        GRPOAligner([])
    with pytest.raises(NotImplementedError):
        DPOAligner().run(cfg)
    with pytest.raises(NotImplementedError):
        MLXExporter().export(tmp_path, tmp_path)
    with pytest.raises(NotImplementedError):
        LiteRTExporter().export(tmp_path, tmp_path)


def test_verifier_reward_uses_verifier():
    gold = {"skill": "nudge", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "good"}]}
    reward = verifier_reward(lambda row, split: [] if row["messages"][-1]["content"] == "good" else ["bad"])
    assert reward([], "good", gold) == 1.0
    assert reward([], "bad", gold) < 1.0
