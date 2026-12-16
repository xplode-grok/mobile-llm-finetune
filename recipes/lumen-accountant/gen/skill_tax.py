"""Skill 5: retrieved rules-pack snippets + code-computed aggregates -> grounded tax/savings ideas with citations.

Rule values are counterfactual (randomized per example) so the model learns to read the pack, not memorize law.
"""
from __future__ import annotations

import random

from .common import a_calls, call, example, prompt, tool_msg, tools, ledger_schema_compact
from .skill_tools import ASSISTANT_TOOLS, Ctx

# (key, tag, title, summary template, param builder)
RULE_KINDS = {
    "life_insurance": ("deduction", "Life insurance premiums", "Premiums for life policies of {min_years}+ years are deductible up to {cap} per year."),
    "health_insurance": ("deduction", "Health insurance premiums", "Own health insurance premiums are deductible up to {cap}; combined with life insurance the total may not exceed {combined_cap}."),
    "parents_health": ("deduction", "Parents' health insurance", "Health insurance premiums paid for parents are deductible up to {cap}, if each parent's income is below {parent_income_cap}."),
    "retirement_fund": ("investment", "Retirement fund contributions", "Contributions to approved retirement funds are deductible up to {pct} of assessable income, capped at {cap}; units must be held {hold_years} years."),
    "savings_fund": ("investment", "Tax-saving equity fund", "Purchases of designated savings fund units are deductible up to {pct} of income, capped at {cap}; holding period {hold_years} years."),
    "donation": ("deduction", "Charitable donations", "Donations to registered charities are deductible up to {pct} of net income after other deductions."),
    "education_donation": ("deduction", "Education donations", "Donations to approved schools count at {multiplier}x their amount, within the overall donation limit."),
    "mortgage_interest": ("deduction", "Home loan interest", "Interest on a loan for your residence is deductible up to {cap} per year."),
    "child_allowance": ("allowance", "Child allowance", "An allowance of {amount} per child under {age} who has no income."),
    "spouse_allowance": ("allowance", "Spouse allowance", "{amount} if your spouse has no income and you file jointly or your spouse does not file."),
    "e_receipt": ("deduction", "Domestic e-receipt spending", "Purchases with e-tax invoices between {start} and {end} are deductible up to {cap}."),
    "freelance_expense": ("deduction", "Freelance flat-rate expenses", "Freelance income may deduct a flat {pct} of gross receipts, capped at {cap}, instead of actual expenses."),
    "filing_deadline": ("deadline", "Annual filing deadline", "Paper returns are due {paper}; online filing is due {online}."),
    "social_security": ("deduction", "Social security contributions", "Mandatory social security contributions are fully deductible."),
}
# questions -> rule kinds that answer them
QUESTIONS = [
    (["How can I lower my tax this year?", "Any ways to save tax before year end?", "[scheduled] quarterly tax review"],
     ["ปีนี้ลดหย่อนภาษีเพิ่มได้ยังไงบ้าง", "[scheduled] ทบทวนภาษีรายไตรมาส"], None, ["deduction", "investment"]),
    (["Should I put more into my retirement fund?", "is it worth topping up retirement contributions?"], ["ควรซื้อกองทุนเลี้ยงชีพเพิ่มไหม"], ["retirement_fund", "savings_fund"], ["investment"]),
    (["Can I deduct my insurance premiums?", "does my health insurance count for tax?"], ["ค่าเบี้ยประกันลดหย่อนได้ไหม"], ["life_insurance", "health_insurance", "parents_health"], ["deduction"]),
    (["Do my donations reduce my tax?"], ["เงินบริจาคลดหย่อนได้เท่าไหร่"], ["donation", "education_donation"], ["deduction"]),
    (["When do I have to file?", "what's the filing deadline?"], ["ต้องยื่นภาษีภายในวันไหน"], ["filing_deadline"], ["deadline"]),
    (["I freelance on the side, what can I deduct?"], ["รับงานฟรีแลนซ์ หักค่าใช้จ่ายได้เท่าไหร่"], ["freelance_expense"], ["deduction"]),
]
UNANSWERABLE = [
    ("Can I deduct my crypto trading losses?", "ขาดทุนคริปโตเอามาหักภาษีได้ไหม", "crypto losses"),
    ("Is my EV purchase tax deductible?", "ซื้อรถไฟฟ้าลดหย่อนภาษีได้ไหม", "electric vehicle purchases"),
    ("Can I claim my home office?", "ค่าออฟฟิศที่บ้านหักได้ไหม", "home office expenses"),
    ("Do I owe tax on my foreign rental income?", "รายได้ค่าเช่าจากต่างประเทศต้องเสียภาษีไหม", "foreign rental income"),
    ("Can I deduct my gym membership?", "ค่าฟิตเนสลดหย่อนได้ไหม", "gym memberships"),
]
FICTIONAL_JURS = ["XA", "XB", "XC"]
TAG_ABBR = {"deduction": "DED", "investment": "INV", "allowance": "ALW", "deadline": "DL"}


class TaxGen:
    def __init__(self, rng: random.Random, cfg: dict, split: str):
        self.rng, self.cfg = rng, cfg

    def _rules(self, c: Ctx, jur: str, year: int) -> dict[str, dict]:
        r = c.r
        big = lambda s: c.money(c.amt(s))
        out = {}
        for i, (k, (tag, title, tpl)) in enumerate(RULE_KINDS.items()):
            p = {"cap": big(40), "combined_cap": big(60), "min_years": r.choice([5, 8, 10]), "parent_income_cap": big(20),
                 "pct": f"{r.choice([10, 15, 20, 30, 40, 50])}%", "hold_years": r.choice([5, 8, 10]), "multiplier": r.choice([1.5, 2]),
                 "amount": big(15), "age": r.choice([18, 20, 25]), "start": f"{year}-01-{r.randint(1, 20):02d}", "end": f"{year}-02-{r.randint(10, 28):02d}",
                 "paper": f"{year + 1}-03-31", "online": f"{year + 1}-04-{r.choice([8, 15, 30])}"}
            rid = f"{jur}-{year}-{TAG_ABBR[tag]}-{r.randint(1, 99):02d}{i}"
            out[k] = {"id": rid, "title": title, "tags": [tag], "text": tpl.format(**p)}
        return out

    def make(self) -> dict:
        r = self.rng
        c = Ctx(r)
        jur = c.jur if r.random() < 0.6 else r.choice(FICTIONAL_JURS)
        year = c.today.year
        rules = self._rules(c, jur, year)
        unanswerable = r.random() < self.cfg.get("refusal_rate", 0.2)

        if unanswerable:
            en_q, th_q, topic = r.choice(UNANSWERABLE)
            q = th_q if c.lang == "th" else en_q
            relevant = []
            snippets = r.sample(list(rules.values()), r.randint(1, 3))
            tags = ["deduction"]
        else:
            en_qs, th_qs, kinds, tags = r.choice(QUESTIONS)
            q = r.choice(th_qs if c.lang == "th" else en_qs)
            if kinds is None:
                kinds = r.sample([k for k in RULE_KINDS if RULE_KINDS[k][0] in ("deduction", "investment")], r.randint(2, 3))
            relevant = [rules[k] for k in kinds]
            distract = r.sample([v for k, v in rules.items() if k not in kinds], r.randint(0, 2))
            snippets = relevant + distract
            r.shuffle(snippets)

        # code-computed headroom for relevant rules
        heads = []
        for rule in relevant:
            if rule["tags"][0] in ("deadline",):
                continue
            lim, used = c.amt(40), c.amt(15)
            if r.random() < 0.25:
                used = lim  # already maxed
            heads.append({"rule_id": rule["id"], "used": c.money(min(used, lim)), "limit": c.money(lim),
                          "remaining": c.money(max(lim - used, 0)), "est_saving_if_maxed": c.money(max(lim - used, 0) * r.choice([5, 10, 15, 20, 25]) // 100)})
        aggregates = {"tax_year": str(year), "income_total": c.money(c.amt(250)), "marginal_rate": f"{r.choice([5, 10, 15, 20, 25, 30])}%", "headroom": heads}
        search = {"pack": f"{jur} {year}.{r.randint(1, 4)}", "results": snippets}

        calls = [call("get_tax_aggregates", tax_year=str(year)), call("search_rules", query=q.replace("[scheduled] ", ""), tags=tags)]
        ans = self._answer(c, q, relevant, heads, search["pack"], aggregates)
        msgs = [{"role": "system", "content": prompt("assistant", ledger_schema=ledger_schema_compact(), context=c.context_line().replace(f"jurisdiction={c.jur}", f"jurisdiction={jur}"))},
                {"role": "user", "content": q}, a_calls(*calls),
                tool_msg("get_tax_aggregates", aggregates), tool_msg("search_rules", search),
                {"role": "assistant", "content": ans}]
        return example("tax", msgs, tools(ASSISTANT_TOOLS), lang=c.lang, refusal=unanswerable,
                       provided_rule_ids=[s["id"] for s in snippets], relevant_rule_ids=[x["id"] for x in relevant])

    def _answer(self, c: Ctx, q: str, relevant: list, heads: list, pack: str, agg: dict) -> str:
        th = c.lang == "th"
        if not relevant:
            topic = next(t for e, h, t in UNANSWERABLE if q in (e, h))
            return (f"ชุดกฎภาษีที่ติดตั้งอยู่ ({pack}) ไม่มีข้อกำหนดเรื่องนี้ จึงไม่ขอเดาครับ ลองอัปเดตชุดกฎ หรือสอบถามกรมสรรพากร/นักบัญชี"
                    if th else
                    f"Your installed rules pack ({pack}) has no rule covering {topic}, so I won't guess. Check for a pack update or ask your tax office or an accountant.")
        hmap = {h["rule_id"]: h for h in heads}
        lines = []
        for rule in relevant:
            h = hmap.get(rule["id"])
            cite = f"[{rule['id']}]"
            if h is None:
                lines.append(f"- {rule['title']}: {rule['text']} {cite}")
            elif h["remaining"] == c.money(0):
                lines.append(f"- {rule['title']}: " + (f"ใช้สิทธิเต็มแล้ว ({h['used']} จาก {h['limit']}) {cite}" if th else f"already maxed ({h['used']} of {h['limit']}). {cite}"))
            else:
                lines.append(f"- {rule['title']}: " + (
                    f"ยังเหลือสิทธิ {h['remaining']} (ใช้ไป {h['used']} จาก {h['limit']}) ถ้าใช้เต็มประหยัดภาษีได้ประมาณ {h['est_saving_if_maxed']} {cite}" if th else
                    f"{h['remaining']} of room left ({h['used']} used of {h['limit']}); using it all saves about {h['est_saving_if_maxed']}. {cite}"))
        head = (f"จากชุดกฎ {pack} และอัตราภาษีส่วนเพิ่ม {agg['marginal_rate']} ของคุณ:" if th else
                f"Based on your {pack} rules pack and your {agg['marginal_rate']} marginal rate:")
        tail = ("ตัวเลขคำนวณจากข้อมูลในเครื่อง ตรวจสอบเงื่อนไขของแต่ละข้อก่อนตัดสินใจ" if th else
                "Figures are computed from your on-device ledger; check each rule's conditions before acting.")
        return "\n".join([head] + lines + [tail])
