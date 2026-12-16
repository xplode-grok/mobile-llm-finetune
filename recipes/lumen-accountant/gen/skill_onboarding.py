"""Skill 6: onboarding interview. Record the last answer, then ask the next most useful question.

The pack's profile schema (field priority + ask_if conditions) is randomized per jurisdiction so the
model learns to follow the schema in context instead of a memorized order.
"""
from __future__ import annotations

import random

from .common import a_calls, call, example, prompt, tool_msg, tools

COUNTRIES = [("TH", "Thailand", "ไทย"), ("US", "the US", "อเมริกา"), ("GB", "the UK", "อังกฤษ"), ("DE", "Germany", "เยอรมนี"),
             ("SG", "Singapore", "สิงคโปร์"), ("JP", "Japan", "ญี่ปุ่น"), ("VN", "Vietnam", "เวียดนาม"), ("AU", "Australia", "ออสเตรเลีย")]

# field -> (type, options, en question, th question)
FIELDS = {
    "country": ("country", None, "Which country do you file taxes in?", "คุณยื่นภาษีที่ประเทศไหน"),
    "tax_residency": ("enum", ["resident", "non_resident", "unsure"], "Are you a tax resident there this year?", "ปีนี้คุณเป็นผู้มีถิ่นที่อยู่ทางภาษีในประเทศนั้นไหม"),
    "employment": ("multi", ["salaried", "self_employed", "freelance", "investor", "retired", "student"], "How do you earn income? Pick all that apply.", "รายได้ของคุณมาจากทางไหนบ้าง เลือกได้หลายข้อ"),
    "filing_status": ("enum", ["single", "married_joint", "married_separate", "head_of_household"], "What's your filing status?", "สถานะการยื่นภาษีของคุณคืออะไร"),
    "spouse_has_income": ("bool", None, "Does your spouse have their own income?", "คู่สมรสมีรายได้ของตัวเองไหม"),
    "num_children": ("int", None, "How many children do you support?", "คุณมีบุตรที่ต้องดูแลกี่คน"),
    "supports_parents": ("bool", None, "Do you financially support your parents?", "คุณช่วยเลี้ยงดูพ่อแม่ไหม"),
    "parents_over_60": ("bool", None, "Are they over 60?", "พ่อแม่อายุเกิน 60 ปีไหม"),
    "has_mortgage": ("bool", None, "Do you have a home loan on the place you live in?", "คุณมีสินเชื่อบ้านสำหรับที่อยู่อาศัยไหม"),
    "has_life_insurance": ("bool", None, "Do you pay for life insurance?", "คุณจ่ายเบี้ยประกันชีวิตไหม"),
    "has_health_insurance": ("bool", None, "Do you pay for private health insurance?", "คุณจ่ายเบี้ยประกันสุขภาพไหม"),
    "retirement_contributions": ("bool", None, "Do you contribute to a retirement or pension fund?", "คุณออมในกองทุนเพื่อการเกษียณไหม"),
    "freelance_expense_method": ("enum", ["flat_rate", "actual"], "For freelance income, do you claim a flat-rate deduction or actual expenses?", "รายได้ฟรีแลนซ์ คุณหักค่าใช้จ่ายแบบเหมาหรือตามจริง"),
    "foreign_income": ("bool", None, "Do you have any income from abroad?", "คุณมีรายได้จากต่างประเทศไหม"),
    "makes_donations": ("bool", None, "Do you donate to charities?", "คุณบริจาคเงินให้องค์กรการกุศลไหม"),
}
CONDITIONS = {
    "spouse_has_income": {"field": "filing_status", "op": "in", "value": ["married_joint", "married_separate"]},
    "parents_over_60": {"field": "supports_parents", "op": "eq", "value": True},
    "freelance_expense_method": {"field": "employment", "op": "contains", "value": "freelance"},
}
CORE = ["country", "tax_residency"]
CLARIFY = {
    "tax_residency": ("Did you spend more than half of this year living there? A yes usually means resident.", "ปีนี้คุณอยู่ในประเทศนั้นเกินครึ่งปีไหม ถ้าใช่ส่วนใหญ่ถือเป็นผู้มีถิ่นที่อยู่"),
    "employment": ("Do you get a regular salary, run a business, do freelance work, or earn from investments? Pick any that apply.", "มีเงินเดือนประจำ ทำธุรกิจ รับงานฟรีแลนซ์ หรือมีรายได้จากการลงทุน เลือกได้หลายข้อ"),
    "foreign_income": ("Any pay, rent, dividends or interest paid to you from outside the country this year?", "ปีนี้มีเงินเดือน ค่าเช่า เงินปันผล หรือดอกเบี้ยจากต่างประเทศเข้ามาไหม"),
    "filing_status": ("Are you single, or married? If married, do you file one return together or separately?", "โสดหรือแต่งงานแล้ว ถ้าแต่งงานแล้วยื่นรวมหรือแยกกัน"),
    "has_mortgage": ("Are you paying off a loan for the home you live in?", "ตอนนี้ผ่อนบ้านที่อยู่อาศัยอยู่ไหม"),
    "supports_parents": ("Do you regularly give money to your parents for living costs?", "คุณให้เงินพ่อแม่ใช้จ่ายเป็นประจำไหม"),
}
UNCLEAR = [("hmm not sure", "ไม่แน่ใจ"), ("it's complicated", "ซับซ้อนนิดหน่อย"), ("what do you mean?", "หมายถึงอะไร"), ("depends", "แล้วแต่")]


def holds(cond: dict | None, prof: dict) -> bool:
    if not cond:
        return True
    v = prof.get(cond["field"])
    if v is None:
        return False
    if cond["op"] == "eq":
        return v == cond["value"]
    if cond["op"] == "in":
        return v in cond["value"]
    if cond["op"] == "contains":
        return cond["value"] in v
    raise ValueError(cond)


def next_field(schema: list[dict], prof: dict) -> str | None:
    for f in sorted(schema, key=lambda x: x["priority"]):
        if f["field"] not in prof and holds(f.get("ask_if"), prof):
            return f["field"]
    return None


class OnboardingGen:
    def __init__(self, rng: random.Random, cfg: dict, split: str):
        self.rng, self.cfg = rng, cfg

    def _schema(self, with_pack: bool) -> list[dict]:
        r = self.rng
        out = [{"field": f, "priority": i + 1, "type": FIELDS[f][0]} for i, f in enumerate(CORE)]
        if not with_pack:
            return out
        pool = [f for f in FIELDS if f not in CORE]
        pack = r.sample(pool, r.randint(6, len(pool)))
        # dependents must come after their condition field
        for dep, cond in CONDITIONS.items():
            if dep in pack and cond["field"] not in pack:
                pack.remove(dep)
        r.shuffle(pack)
        pos = {f: i for i, f in enumerate(pack)}
        pack.sort(key=lambda f: pos[CONDITIONS[f]["field"]] + 0.5 if f in CONDITIONS else pos[f])
        for i, f in enumerate(pack):
            e = {"field": f, "priority": 10 + i, "type": FIELDS[f][0]}
            if FIELDS[f][1]:
                e["options"] = FIELDS[f][1]
            if f in CONDITIONS:
                e["ask_if"] = CONDITIONS[f]
            out.append(e)
        return out

    def _value(self, field: str):
        r = self.rng
        t, opts, *_ = FIELDS[field]
        if t == "country":
            return r.choice(COUNTRIES)[0]
        if t == "enum":
            return r.choice(opts)
        if t == "multi":
            return sorted(r.sample(opts[:4], r.randint(1, 2)), key=opts.index)
        if t == "int":
            return r.choice([0, 0, 1, 2, 3])
        return r.random() < 0.5

    def _answer(self, field: str, v, th: bool) -> str:
        r = self.rng
        t = FIELDS[field][0]
        if t == "country":
            c = next(x for x in COUNTRIES if x[0] == v)
            return r.choice([f"ยื่นที่{c[2]}", c[2]]) if th else r.choice([f"I live in {c[1]}", c[1].replace("the ", ""), f"{c[1]}, been here 3 years"])
        if t == "bool":
            return (r.choice(["ใช่", "มีครับ", "ค่ะ มี"]) if v else r.choice(["ไม่", "ไม่มี", "ไม่ค่ะ"])) if th else \
                   (r.choice(["yes", "yeah", "yep, I do"]) if v else r.choice(["no", "nope", "not really, no"]))
        if t == "int":
            return (f"{v} คน" if v else "ไม่มีลูก") if th else (r.choice([str(v), "one" if v == 1 else f"{v} kids"]) if v else "none")
        if t == "multi":
            en = {"salaried": "a salary", "self_employed": "my own business", "freelance": "freelance gigs", "investor": "investments"}
            ths = {"salaried": "เงินเดือน", "self_employed": "ธุรกิจส่วนตัว", "freelance": "งานฟรีแลนซ์", "investor": "เงินลงทุน"}
            return (" กับ ".join(ths[x] for x in v)) if th else ("mostly " if r.random() < 0.3 else "") + " and ".join(en[x] for x in v)
        en = {"resident": "yes, resident", "non_resident": "no, I'm here less than half the year", "unsure": "not sure honestly",
              "single": "single", "married_joint": "married, we file together", "married_separate": "married but we file separately",
              "head_of_household": "single parent", "flat_rate": "the flat rate", "actual": "actual receipts"}
        ths = {"resident": "ใช่", "non_resident": "ไม่ใช่ อยู่ไม่ถึงครึ่งปี", "unsure": "ไม่แน่ใจ", "single": "โสด", "married_joint": "แต่งงานแล้ว ยื่นรวม",
               "married_separate": "แต่งงานแล้ว แยกยื่น", "head_of_household": "เลี้ยงลูกคนเดียว", "flat_rate": "แบบเหมา", "actual": "ตามจริง"}
        return (ths if th else en)[v]

    def _ask(self, field: str, th: bool, clarify: bool = False) -> dict:
        t, opts, en_q, th_q = FIELDS[field]
        q = th_q if th else en_q
        if clarify:
            hint = CLARIFY.get(field)
            q = (hint[1] if th else hint[0]) if hint else (("ขอถามให้ชัดขึ้นนะครับ: " if th else "To be specific: ") + q)
        args = {"field": field, "question": q}
        if opts:
            args["options"] = opts
        elif t == "bool":
            args["options"] = ["ใช่", "ไม่ใช่"] if th else ["Yes", "No"]
        return call("ask_user", **args)

    def make(self) -> dict:
        r = self.rng
        th = r.random() < 0.4
        tl = tools(["update_tax_profile", "ask_user"])
        sys = lambda schema, prof: {"role": "system", "content": prompt("onboarding", profile_schema=schema, profile=prof)}
        start = "[onboarding] start" if r.random() < 0.5 else ("ช่วยตั้งค่าภาษีให้หน่อย" if th else "let's set up my taxes")

        if r.random() < 0.08:  # first turn
            schema = self._schema(False)
            msgs = [sys(schema, {}), {"role": "user", "content": start}, a_calls(self._ask("country", th))]
            return example("onboarding", msgs, tl, lang=th and "th" or "en", turn="first", asked="country", updates={})

        # the pack schema is only known once the country is; before that only core fields exist
        with_pack = r.random() < 0.85
        schema = self._schema(with_pack)
        prof: dict = {}
        steps = r.randint(1, len(schema) - 1) if with_pack else 0
        if not with_pack:
            schema = self._schema(False)
        for _ in range(steps):
            f = next_field(schema, prof)
            if f is None:
                break
            prof[f] = self._value(f)
        asked = next_field(schema, prof)
        if asked is None:  # walked to the end; back off one
            asked = list(prof)[-1]
            prof.pop(asked)
        prior = dict(prof)
        unclear = r.random() < self.cfg.get("unclear_rate", 0.12) and FIELDS[asked][0] != "country"
        updates: dict = {}
        if unclear:
            ans = r.choice(UNCLEAR)[1 if th else 0]
        else:
            v = self._value(asked)
            updates[asked] = v
            ans = self._answer(asked, v, th)
            # volunteered extra info ("married, 2 kids")
            if (asked == "filing_status" and v.startswith("married") and "num_children" not in prof
                    and "num_children" in [f["field"] for f in schema] and r.random() < 0.4):
                k = r.choice([1, 2, 3])
                updates["num_children"] = k
                ans += f" มีลูก {k} คน" if th else (", one kid" if k == 1 else f", {k} kids")
        prof.update(updates)
        nxt = asked if unclear else next_field(schema, prof)
        msgs = [sys(schema, prior), {"role": "user", "content": "[onboarding] continue" if r.random() < 0.7 else start},
                a_calls(self._ask(asked, th)), tool_msg("ask_user", {"answer": ans})]
        if nxt is None:
            updates["onboarding_complete"] = True
            msgs += [a_calls(call("update_tax_profile", updates=updates)), tool_msg("update_tax_profile", {"ok": True}),
                     {"role": "assistant", "content": ("เก็บข้อมูลภาษีครบแล้ว จะใช้ข้อมูลนี้หาโอกาสลดหย่อนให้คุณ" if th else
                                                       "Your tax profile is complete. I'll use it to look for deductions that apply to you.")}]
        elif unclear:
            msgs.append(a_calls(self._ask(asked, th, clarify=True)))
        else:
            msgs.append(a_calls(call("update_tax_profile", updates=updates), self._ask(nxt, th)))
        return example("onboarding", msgs, tl, lang="th" if th else "en", turn="complete" if nxt is None else "unclear" if unclear else "mid",
                       asked=nxt, updates=updates)
