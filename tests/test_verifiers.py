import copy
import json

from pipeline.datagen.verify import (candidates, check_grounding, check_json, check_schema, check_structure,
                                     fingerprint, verify_splits, _schema_validator)
from tests.conftest import LUMEN


def row(skill="parse", user="Paid 350.00 THB at 7-ELEVEN, balance 12,450.50", assistant=None, **kw):
    if assistant is None:
        assistant = '{"transactions":[{"amount":"350.00","currency":"THB","balance_after":"12450.50"}]}'
    r = {"id": kw.pop("id", "x"), "skill": skill, "messages": [
        {"role": "system", "content": "Extract."}, {"role": "user", "content": user},
        {"role": "assistant", "content": assistant}]}
    r.update(kw)
    return r


def test_structure_flags_bad_rows():
    assert check_structure(row()) == []
    assert "messages missing or empty" in check_structure({"skill": "parse"})
    bad = row()
    bad["messages"][2]["content"] = ""
    assert any("empty assistant" in e for e in check_structure(bad))
    bad = row()
    bad["messages"][2]["tool_calls"] = [{"type": "function", "function": {"name": "", "arguments": {}}}]
    assert any("malformed tool call" in e for e in check_structure(bad))


def test_json_validity_only_for_json_skills():
    assert check_json(row(assistant='{"transactions": []}'), ["parse"]) == []
    assert check_json(row(assistant='\x60\x60\x60json\n{"transactions": []}\n\x60\x60\x60'), ["parse"]) == []
    assert check_json(row(assistant='{"transactions": [}'), ["parse"])
    assert check_json(row(skill="nudge", assistant="not json"), ["parse"]) == []


def test_schema_validation_uses_recipe_schema():
    v = {"parse": _schema_validator(LUMEN / "schema" / "transaction.schema.json")}
    ok = row(assistant=json.dumps({"transactions": [{"type": "purchase", "direction": "debit", "amount": "350.00",
                                                     "currency": "THB"}]}))
    assert check_schema(ok, v) == []
    bad_enum = row(assistant=json.dumps({"transactions": [{"type": "teleport", "direction": "debit", "amount": "350.00",
                                                           "currency": "THB"}]}))
    assert any("schema" in e for e in check_schema(bad_enum, v))
    missing = row(assistant=json.dumps({"transactions": [{"amount": "350.00"}]}))
    assert check_schema(missing, v)
    extra = row(assistant=json.dumps({"transactions": [], "surprise": 1}))
    assert check_schema(extra, v)


def test_number_candidates_handle_locales_csv_and_ocr():
    assert "1355.92" in candidates("1.355,92")
    assert "1234.5" in candidates("1,234.50")
    assert {"1234", "1.234"} <= candidates("1,234")
    assert "10" in candidates("10,00")
    assert {"5136", "22.24"} <= candidates("5136,22.24")
    assert {"12420", "223590"} <= candidates("12420,223590")
    assert "1819" in candidates("1, 819")


FIELDS = ["amount", "balance_after", "original_amount", "fee", "account", "reference", "n", "of"]


def test_grounding_accepts_grounded_numbers_and_rejects_invented_ones():
    assert check_grounding(row(), ["parse"], FIELDS) == []
    invented = row(assistant='{"transactions":[{"amount":"351.00","currency":"THB"}]}')
    errs = check_grounding(invented, ["parse"], FIELDS)
    assert errs and "351" in errs[0]
    # dates are normalised (Buddhist Era -> Gregorian) so they are not checked
    dated = row(user="paid 350.00 on 12/03/69", assistant='{"transactions":[{"date":"2026-03-12","amount":"350.00"}]}')
    assert check_grounding(dated, ["parse"], FIELDS) == []
    # skills outside the list are skipped
    assert check_grounding(invented | {"skill": "nudge"}, ["parse"], FIELDS) == []


def test_grounding_tolerates_ocr_noise_in_source():
    r = row(user="APPLE.COM 1, 819 JPY and total 2O,268.82",
            assistant='{"transactions":[{"amount":"1819"},{"amount":"20268.82"}]}')
    assert check_grounding(r, ["parse"], FIELDS) == []


def test_grounding_on_free_text_checks_all_numbers():
    ok = row(skill="nudge", user='{"spent":"45,400","limit":"44,180"}', assistant="You spent 45,400 of 44,180.")
    assert check_grounding(ok, ["nudge"], []) == []
    bad = row(skill="nudge", user='{"spent":"45,400"}', assistant="You spent 45,900.")
    assert check_grounding(bad, ["nudge"], [])


def test_dedupe_and_heldout_leakage():
    a, b = row(id="a"), row(id="b", user="Paid 10.00", assistant='{"transactions":[{"amount":"10.00"}]}')
    dup_of_a = copy.deepcopy(a)
    dup_of_a["id"] = "c"
    splits = {"train": [a, copy.deepcopy(a)], "valid": [b], "test": [dup_of_a]}
    kept, rep = verify_splits(splits, {"dedupe": True, "heldout_split": "test"}, LUMEN)
    assert len(kept["train"]) == 1 and len(kept["valid"]) == 1 and kept["test"] == []
    assert rep["heldout_leakage"] == 1
    assert fingerprint(a) == fingerprint(dup_of_a)


def test_recipe_verifier_plugin_rejects_rows():
    kept, rep = verify_splits({"train": [row()]}, {}, LUMEN, recipe_verifier=lambda r, s: ["nope"])
    assert kept["train"] == [] and rep["splits"]["train"]["rejected"] == 1
