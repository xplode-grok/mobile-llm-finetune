"""Skill 3: tool calling over the local ledger (SQL, stats, budgets, recurring, calculate)."""
from __future__ import annotations

import random
from datetime import date

from . import world as W
from .common import a_calls, call, example, ledger_schema_compact, prompt, tool_msg, tools

ASSISTANT_TOOLS = ["query_ledger", "get_spending_summary", "get_budget_status", "list_recurring", "calculate",
                   "search_rules", "get_tax_profile", "get_tax_aggregates", "update_transaction_category", "set_budget"]

CAT_NAMES = {
    "food_dining": ("eating out", "ค่าอาหารนอกบ้าน"), "groceries": ("groceries", "ของใช้เข้าบ้าน"),
    "transport": ("transport", "ค่าเดินทาง"), "shopping": ("shopping", "ช้อปปิ้ง"),
    "subscriptions": ("subscriptions", "ค่าสมาชิกรายเดือน"), "entertainment": ("entertainment", "ความบันเทิง"),
    "travel": ("travel", "ท่องเที่ยว"), "health_medical": ("medical stuff", "ค่ารักษาพยาบาล"),
    "fuel": ("fuel", "ค่าน้ำมัน"), "housing_rent": ("rent", "ค่าเช่าบ้าน"), "utilities": ("utilities", "ค่าน้ำค่าไฟ"), "personal_care": ("gym and personal care", "ดูแลตัวเอง"),
}
EN_MONTH_LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
TH_MONTH_LONG = ["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน", "กรกฎาคม", "สิงหาคม", "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม"]
HOMES = [("THB", "TH", 0.65), ("USD", "US", 0.1), ("EUR", "DE", 0.08), ("SGD", "SG", 0.07), ("GBP", "GB", 0.05), ("JPY", "JP", 0.05)]


class Ctx:
    """Per-example world: today, home currency, language, money formatting."""

    def __init__(self, r: random.Random):
        self.r = r
        cur, region, _ = r.choices(HOMES, [h[2] for h in HOMES])[0]
        self.cur, self.region = cur, region
        self.lang = "th" if region == "TH" and r.random() < 0.45 else "en"
        self.today = date(2026, r.randint(2, 12), r.randint(1, 28))
        y, m = self.today.year, self.today.month
        self.this_month = f"{y}-{m:02d}"
        self.last_month = f"{y}-{m-1:02d}" if m > 1 else f"{y-1}-12"
        self.ytd_start = f"{y}-01-01"
        self.jur = {"TH": "TH", "US": "US-CA", "DE": "DE", "SG": "SG", "GB": "GB", "JP": "JP"}[region]

    def money(self, minor: int) -> str:
        return W.money(self.r, minor, self.cur, "en", "sym_pre")

    def amt(self, scale: float = 1.0) -> int:
        return W.rand_minor(self.r, self.cur, scale)

    def context_line(self) -> str:
        return (f"today={self.today.isoformat()}; this_month={self.this_month}; last_month={self.last_month}; "
                f"ytd_start={self.ytd_start}; home_currency={self.cur}; jurisdiction={self.jur}")

    def month_h(self, ym: str) -> str:
        y, m = map(int, ym.split("-"))
        return f"{TH_MONTH_LONG[m-1]} {y + 543}" if self.lang == "th" else f"{EN_MONTH_LONG[m-1]} {y}"

    def pick(self, en: str | list, th: str | list) -> str:
        v = th if self.lang == "th" else en
        return self.r.choice(v) if isinstance(v, list) else v


def _sys(c: Ctx) -> dict:
    return {"role": "system", "content": prompt("assistant", ledger_schema=ledger_schema_compact(), context=c.context_line())}


class ToolsGen:
    def __init__(self, rng: random.Random, cfg: dict, split: str):
        self.rng, self.cfg = rng, cfg
        self.scenarios = [
            (self.cat_total, 3), (self.top_merchants, 2), (self.merchant_ytd, 2), (self.compare_avg, 2),
            (self.budget, 2), (self.subscriptions, 2), (self.ratio_calc, 2), (self.largest, 1), (self.refund_check, 1),
            (self.recategorize, 1.5), (self.set_budget, 1), (self.restraint, 1.5),
        ]

    def make(self) -> dict:
        fn = self.rng.choices([s[0] for s in self.scenarios], [s[1] for s in self.scenarios])[0]
        c = Ctx(self.rng)
        msgs, meta = fn(c)
        return example("tools", [_sys(c)] + msgs, tools(ASSISTANT_TOOLS), scenario=fn.__name__, lang=c.lang, **meta)

    # ------------------------------------------------------------------ scenarios
    def cat_total(self, c: Ctx):
        r = c.r
        cat = r.choice(list(CAT_NAMES))
        ym, rel = r.choice([(c.this_month, "this"), (c.last_month, "last"), (c.last_month, "abs")])
        en_p = {"this": "this month", "last": "last month", "abs": f"in {c.month_h(ym)}"}[rel]
        th_p = {"this": "เดือนนี้", "last": "เดือนที่แล้ว", "abs": f"เดือน{c.month_h(ym)}"}[rel]
        q = c.pick([f"How much did I spend on {CAT_NAMES[cat][0]} {en_p}?", f"{CAT_NAMES[cat][0]} total {en_p}?", f"what's my {CAT_NAMES[cat][0]} spend {en_p}"],
                   [f"{th_p}ใช้{CAT_NAMES[cat][1]}ไปเท่าไหร่", f"{CAT_NAMES[cat][1]}{th_p}รวมเท่าไร"])
        total, n = c.amt(4), r.randint(1, 40)
        if r.random() < 0.5:
            sql = f"SELECT SUM(amount_home_minor) AS total_minor, COUNT(*) AS n FROM v_spending WHERE category='{cat}' AND month='{ym}'"
            tc, res = call("query_ledger", sql=sql), [{"total": c.money(total), "n": n}]
        else:
            tc = call("get_spending_summary", period=ym, category=cat)
            res = {"period": ym, "category": cat, "total": c.money(total), "count": n}
        ans = c.pick(f"You spent {c.money(total)} on {CAT_NAMES[cat][0]} {en_p} ({n} transactions).",
                     f"{th_p}คุณใช้{CAT_NAMES[cat][1]}ไป {c.money(total)} ({n} รายการ)")
        return [{"role": "user", "content": q}, a_calls(tc), tool_msg(tc["function"]["name"], res), {"role": "assistant", "content": ans}], \
            {"acceptable_tools": ["query_ledger", "get_spending_summary"]}

    def top_merchants(self, c: Ctx):
        r = c.r
        q = c.pick(["Where did most of my money go last month?", "top 5 merchants last month", "Who am I paying the most? last month"],
                   ["เดือนที่แล้วเงินหมดไปกับร้านไหนมากสุด", "ขอ 5 ร้านที่จ่ายเยอะสุดเดือนที่แล้ว"])
        names = r.sample([m.name for m in W.merchants_for(c.region)], 5)
        amts = sorted((c.amt(3) for _ in names), reverse=True)
        if r.random() < 0.5:
            tc = call("query_ledger", sql=f"SELECT merchant, SUM(amount_home_minor) AS total_minor FROM v_spending WHERE month='{c.last_month}' GROUP BY merchant ORDER BY SUM(amount_home_minor) DESC LIMIT 5")
            res = [{"merchant": n, "total": c.money(a)} for n, a in zip(names, amts)]
        else:
            tc = call("get_spending_summary", period=c.last_month, group_by="merchant")
            res = {"period": c.last_month, "groups": [{"merchant": n, "total": c.money(a)} for n, a in zip(names, amts)]}
        lst = "\n".join(f"{i+1}. {n}: {c.money(a)}" for i, (n, a) in enumerate(zip(names, amts)))
        ans = c.pick(f"Top merchants in {c.month_h(c.last_month)}:\n{lst}", f"ร้านที่จ่ายมากสุดเดือน{c.month_h(c.last_month)}:\n{lst}")
        return [{"role": "user", "content": q}, a_calls(tc), tool_msg(tc["function"]["name"], res), {"role": "assistant", "content": ans}], \
            {"acceptable_tools": ["query_ledger", "get_spending_summary"]}

    def merchant_ytd(self, c: Ctx):
        r = c.r
        m = r.choice(W.merchants_for(c.region))
        q = c.pick([f"How much have I spent at {m.name} this year?", f"{m.name} spend ytd?"], [f"ปีนี้จ่ายให้ {m.name} ไปเท่าไหร่แล้ว"])
        total, n = c.amt(5), r.randint(1, 60)
        sql = f"SELECT SUM(amount_home_minor) AS total_minor, COUNT(*) AS n FROM v_spending WHERE merchant='{m.name.replace(chr(39), chr(39)*2)}' AND date>='{c.ytd_start}'"
        empty = r.random() < 0.15
        res = [{"total": None, "n": 0}] if empty else [{"total": c.money(total), "n": n}]
        if empty:
            ans = c.pick(f"I don't see any {m.name} charges this year.", f"ปีนี้ไม่พบรายการของ {m.name} เลย")
        else:
            ans = c.pick(f"{c.money(total)} at {m.name} since {c.ytd_start}, over {n} transactions.", f"ตั้งแต่ต้นปีจ่ายให้ {m.name} ไป {c.money(total)} ({n} รายการ)")
        return [{"role": "user", "content": q}, a_calls(call("query_ledger", sql=sql)), tool_msg("query_ledger", res), {"role": "assistant", "content": ans}], \
            {"acceptable_tools": ["query_ledger"]}

    def compare_avg(self, c: Ctx):
        r = c.r
        cat = r.choice(list(CAT_NAMES))
        q = c.pick([f"Is my {CAT_NAMES[cat][0]} spending this month normal?", f"am I spending more than usual on {CAT_NAMES[cat][0]}?"],
                   [f"เดือนนี้{CAT_NAMES[cat][1]}เยอะกว่าปกติไหม"])
        base, cur_ = c.amt(4), c.amt(4)
        pct = r.choice(["+12%", "+38%", "+64%", "-9%", "-21%", "+3%"])
        tc = call("get_spending_summary", period="this_month", category=cat, compare_to="rolling_3m_avg")
        res = {"period": c.this_month, "category": cat, "total": c.money(cur_), "baseline": c.money(base), "delta_pct": pct, "days_elapsed": c.today.day}
        up = pct.startswith("+") and int(pct[1:-1]) >= 20
        ans = c.pick(
            f"{'Higher than usual' if up else 'Roughly normal' if pct.startswith('+') else 'Lower than usual'}: {c.money(cur_)} so far vs a 3-month average of {c.money(base)} ({pct}).",
            f"{'สูงกว่าปกติ' if up else 'ใกล้เคียงปกติ' if pct.startswith('+') else 'ต่ำกว่าปกติ'}: เดือนนี้ {c.money(cur_)} เทียบค่าเฉลี่ย 3 เดือน {c.money(base)} ({pct})")
        return [{"role": "user", "content": q}, a_calls(tc), tool_msg("get_spending_summary", res), {"role": "assistant", "content": ans}], \
            {"acceptable_tools": ["get_spending_summary"]}

    def budget(self, c: Ctx):
        r = c.r
        q = c.pick(["Am I over budget anywhere?", "budget check", "how are my budgets looking this month?"], ["เดือนนี้งบเกินหมวดไหนบ้าง", "เช็คงบหน่อย"])
        cats = r.sample(list(CAT_NAMES), r.randint(2, 4))
        rows, over = [], []
        for cat in cats:
            lim = c.amt(5)
            is_over = r.random() < 0.4
            spent = lim + c.amt(1) if is_over else max(1, lim - c.amt(1))
            rows.append({"category": cat, "limit": c.money(lim), "spent": c.money(spent), "status": "over" if is_over else "ok",
                         "projected_month_end": c.money(spent + c.amt(1))})
            if is_over:
                over.append(rows[-1])
        res = {"period": c.this_month, "budgets": rows}
        if over:
            body = "; ".join(f"{o['category']}: {o['spent']} of {o['limit']}" for o in over)
            ans = c.pick(f"Over budget in {len(over)} categor{'y' if len(over) == 1 else 'ies'}: {body}.", f"เกินงบ {len(over)} หมวด: {body}")
        else:
            ans = c.pick("All budgets are on track so far: " + "; ".join(f"{x['category']} {x['spent']} of {x['limit']}" for x in rows) + ".",
                         "ทุกหมวดยังอยู่ในงบ: " + "; ".join(f"{x['category']} {x['spent']}/{x['limit']}" for x in rows))
        return [{"role": "user", "content": q}, a_calls(call("get_budget_status", period="this_month")), tool_msg("get_budget_status", res),
                {"role": "assistant", "content": ans}], {"acceptable_tools": ["get_budget_status"]}

    def subscriptions(self, c: Ctx):
        r = c.r
        q = c.pick(["What subscriptions am I paying for?", "list my subscriptions", "any subscriptions I forgot about?"], ["ตอนนี้จ่ายค่าสมาชิกอะไรอยู่บ้าง"])
        subs = r.sample([m for m in W.MERCHANTS if m.recurring], r.randint(2, 6))
        items = [{"merchant": m.name, "amount": c.money(c.amt(m.scale)), "cadence": "monthly", "last_charged": f"{c.this_month}-{r.randint(1, 28):02d}"} for m in subs]
        res = {"items": items, "monthly_total": c.money(c.amt(2))}
        lst = "\n".join(f"- {i['merchant']}: {i['amount']}/mo" for i in items)
        ans = c.pick(f"{len(items)} active subscriptions, {res['monthly_total']} per month in total:\n{lst}",
                     f"มีค่าสมาชิก {len(items)} รายการ รวม {res['monthly_total']} ต่อเดือน:\n{lst}")
        return [{"role": "user", "content": q}, a_calls(call("list_recurring", status="active")), tool_msg("list_recurring", res),
                {"role": "assistant", "content": ans}], {"acceptable_tools": ["list_recurring"]}

    def ratio_calc(self, c: Ctx):
        """Two lookups then calculate: the model never divides by itself."""
        r = c.r
        cat = r.choice(["housing_rent", "food_dining", "groceries", "transport"])
        q = c.pick([f"What % of my income went to {CAT_NAMES[cat][0]} last month?", f"{CAT_NAMES[cat][0]} as a share of income last month?"],
                   [f"เดือนที่แล้วจ่าย{CAT_NAMES[cat][1]}กี่เปอร์เซ็นต์ของรายได้"])
        sp = c.amt(6)
        inc = sp * r.randint(150, 900) // 100
        e = W.CURRENCIES[c.cur].exp
        inc_s, sp_s = W.canon(inc, c.cur), W.canon(sp, c.cur)
        q1 = call("query_ledger", sql=f"SELECT SUM(amount_home_minor) AS income_minor FROM v_income WHERE month='{c.last_month}'")
        q2 = call("query_ledger", sql=f"SELECT SUM(amount_home_minor) AS spent_minor FROM v_spending WHERE category='{cat}' AND month='{c.last_month}'")
        expr = f"round({sp_s} / {inc_s} * 100, 1)"
        pct = round(sp / inc * 100, 1)
        ans = c.pick(f"{pct}% — {c.money(sp)} on {CAT_NAMES[cat][0]} out of {c.money(inc)} income in {c.month_h(c.last_month)}.",
                     f"{pct}% — จ่าย {c.money(sp)} จากรายได้ {c.money(inc)} ในเดือน{c.month_h(c.last_month)}")
        return [{"role": "user", "content": q}, a_calls(q1, q2),
                tool_msg("query_ledger", [{"income": c.money(inc)}]), tool_msg("query_ledger", [{"spent": c.money(sp)}]),
                a_calls(call("calculate", expression=expr)), tool_msg("calculate", {"result": str(pct)}),
                {"role": "assistant", "content": ans}], {"acceptable_tools": ["query_ledger"], "money_exp": e}

    def largest(self, c: Ctx):
        r = c.r
        q = c.pick(["What was my biggest purchase last month?", "largest expense last month?"], ["เดือนที่แล้วจ่ายก้อนใหญ่สุดคืออะไร"])
        m = r.choice(W.merchants_for(c.region))
        a = c.amt(m.scale * 3)
        d = f"{c.last_month}-{r.randint(1, 28):02d}"
        sql = f"SELECT date, merchant, category, amount_home_minor FROM v_spending WHERE month='{c.last_month}' ORDER BY amount_home_minor DESC LIMIT 1"
        ans = c.pick(f"{m.name}, {c.money(a)} on {d} ({m.category}).", f"{m.name} {c.money(a)} เมื่อ {d} ({m.category})")
        return [{"role": "user", "content": q}, a_calls(call("query_ledger", sql=sql)),
                tool_msg("query_ledger", [{"date": d, "merchant": m.name, "category": m.category, "amount_home": c.money(a)}]),
                {"role": "assistant", "content": ans}], {"acceptable_tools": ["query_ledger"]}

    def refund_check(self, c: Ctx):
        r = c.r
        m = r.choice([x for x in W.merchants_for(c.region) if x.category in ("shopping", "travel")] or W.MERCHANTS)
        q = c.pick([f"Did the {m.name} refund come through?", f"has {m.name} refunded me yet"], [f"{m.name} คืนเงินหรือยัง"])
        sql = f"SELECT date, amount_home_minor, status FROM transactions WHERE type='refund' AND merchant='{m.name}' ORDER BY date DESC LIMIT 3"
        if r.random() < 0.5:
            a, d = c.amt(m.scale), f"{c.this_month}-{r.randint(1, max(1, c.today.day)):02d}"
            st = r.choice(["posted", "pending"])
            res = [{"date": d, "amount_home": c.money(a), "status": st}]
            ans = c.pick(f"Yes — {c.money(a)} from {m.name} on {d} ({st}).", f"ได้แล้ว — {m.name} คืน {c.money(a)} เมื่อ {d} ({st})")
        else:
            res = []
            ans = c.pick(f"No refund from {m.name} in your ledger yet. Card refunds often take 5–10 business days to post.",
                         f"ยังไม่พบเงินคืนจาก {m.name} ในบัญชี ปกติการคืนเงินเข้าบัตรใช้เวลา 5–10 วันทำการ")
        return [{"role": "user", "content": q}, a_calls(call("query_ledger", sql=sql)), tool_msg("query_ledger", res),
                {"role": "assistant", "content": ans}], {"acceptable_tools": ["query_ledger"]}

    def recategorize(self, c: Ctx):
        r = c.r
        m = r.choice([x for x in W.merchants_for(c.region) if x.category in ("travel", "food_dining", "transport", "shopping")])
        d = f"{c.this_month}-{r.randint(1, max(1, c.today.day)):02d}"
        always = r.random() < 0.4
        q = c.pick([f"The {m.name} charge on {d} was for work, mark it as business.", f"{m.name} {d} is a business expense" + (" — always treat it that way" if always else "")],
                   [f"รายการ {m.name} วันที่ {d} เป็นค่าใช้จ่ายธุรกิจ" + (" ต่อไปจัดแบบนี้ตลอด" if always else "")])
        if always and c.lang == "en" and "always" not in q:
            always = False
        tid = r.randint(100, 9999)
        a = c.amt(m.scale)
        sql = f"SELECT id, date, merchant, amount_home_minor FROM transactions WHERE merchant='{m.name}' AND date='{d}'"
        upd = call("update_transaction_category", transaction_id=tid, category="business_expense", apply_to_merchant=always)
        ans = c.pick(f"Done — {m.name} {c.money(a)} on {d} is now business_expense" + (", and future charges will be too." if always else "."),
                     f"เรียบร้อย — {m.name} {c.money(a)} วันที่ {d} ย้ายเป็น business_expense แล้ว" + (" และรายการต่อไปจะจัดแบบนี้อัตโนมัติ" if always else ""))
        return [{"role": "user", "content": q}, a_calls(call("query_ledger", sql=sql)),
                tool_msg("query_ledger", [{"id": tid, "date": d, "merchant": m.name, "amount_home": c.money(a)}]),
                a_calls(upd), tool_msg("update_transaction_category", {"ok": True}), {"role": "assistant", "content": ans}], \
            {"acceptable_tools": ["query_ledger"]}

    def set_budget(self, c: Ctx):
        r = c.r
        cat = r.choice(list(CAT_NAMES))
        a = c.amt(5)
        raw = W.fmt_amount(a, c.cur, "en")
        q = c.pick([f"Set my {CAT_NAMES[cat][0]} budget to {raw} a month", f"budget {raw} for {CAT_NAMES[cat][0]}"], [f"ตั้งงบ{CAT_NAMES[cat][1]} {raw} ต่อเดือน"])
        ans = c.pick(f"Set: {CAT_NAMES[cat][0]} budget is {c.money(a)}/month. I'll warn you when you're on pace to go over.",
                     f"ตั้งงบ{CAT_NAMES[cat][1]} {c.money(a)} ต่อเดือนแล้ว จะเตือนเมื่อมีแนวโน้มเกินงบ")
        return [{"role": "user", "content": q}, a_calls(call("set_budget", category=cat, amount=W.canon(a, c.cur))),
                tool_msg("set_budget", {"ok": True}), {"role": "assistant", "content": ans}], {"acceptable_tools": ["set_budget"]}

    def restraint(self, c: Ctx):
        r = c.r
        en = [("thanks!", "Anytime."), ("what can you do?", "I read your bank alerts and statements on this phone, track spending and budgets, flag unusual spending, and point out tax-saving options from your country's rules pack. Ask me things like \"how much did I spend on food last month?\""),
              ("delete all my transactions", "I can't delete data from chat. To wipe the ledger, go to Settings → Data → Erase ledger; it stays on this device either way."),
              ("can you send my statement to my accountant?", "I can't send anything off this phone. You can export a PDF or CSV from Settings → Export and share it yourself.")]
        th = [("ขอบคุณ", "ยินดีครับ"), ("ทำอะไรได้บ้าง", "ผมอ่าน SMS ธนาคารและสเตทเมนต์ในเครื่องนี้ ติดตามค่าใช้จ่ายและงบ แจ้งเตือนเมื่อใช้จ่ายผิดปกติ และแนะนำสิทธิลดหย่อนภาษีจากชุดกฎของประเทศคุณ"),
              ("ลบรายการทั้งหมดให้หน่อย", "ลบข้อมูลผ่านแชทไม่ได้ครับ ไปที่ ตั้งค่า → ข้อมูล → ลบบัญชีรายการ ข้อมูลทั้งหมดอยู่ในเครื่องนี้เท่านั้น")]
        q, a = r.choice(th if c.lang == "th" else en)
        return [{"role": "user", "content": q}, {"role": "assistant", "content": a}], {"acceptable_tools": [], "restraint": True}
