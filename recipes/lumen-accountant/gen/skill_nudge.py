"""Skill 4: code-computed spending signal -> short, direct nudge (numbers copied, never computed)."""
from __future__ import annotations

import random

from . import world as W
from .common import example, jdump, prompt
from .skill_tools import CAT_NAMES, Ctx

TONES = ["direct", "gentle", "blunt", "playful"]


def _cat(c: Ctx, cat: str) -> str:
    return CAT_NAMES.get(cat, (cat.replace("_", " "), cat))[1 if c.lang == "th" else 0]


class NudgeGen:
    def __init__(self, rng: random.Random, cfg: dict, split: str):
        self.rng, self.cfg = rng, cfg
        self.kinds = [self.budget_breach, self.budget_pace, self.spike, self.sub_creep, self.new_recurring, self.large_txn, self.low_balance]

    def make(self) -> dict:
        r = self.rng
        c = Ctx(r)
        tone = r.choice(TONES)
        kind = r.choice(self.kinds)
        sig, en, th = kind(c, tone)
        text = th if c.lang == "th" else en
        if tone == "playful" and r.random() < 0.5:
            text += r.choice([" 🍜", " 💸", " 👀"])
        # the limit given to the model must hold for the gold text; never truncate a target
        fitting = [n for n in (160, 200, 240, 280) if n >= len(text)]
        max_chars = r.choice(fitting) if fitting else 320
        sys = prompt("nudge", max_chars=str(max_chars), tone=tone, lang="Thai" if c.lang == "th" else "English")
        msgs = [{"role": "system", "content": sys}, {"role": "user", "content": "<signal>" + jdump(sig) + "</signal>"},
                {"role": "assistant", "content": text}]
        return example("nudge", msgs, signal=sig["type"], tone=tone, lang=c.lang, max_chars=max_chars)

    # each returns (signal, english, thai); numbers in text are copied from the signal
    def budget_breach(self, c: Ctx, tone: str):
        r = c.r
        cat = r.choice(list(CAT_NAMES))
        lim = c.amt(5); over = c.amt(1); spent = lim + over
        sig = {"type": "budget_breach", "category": cat, "limit": c.money(lim), "spent": c.money(spent), "over_by": c.money(over),
               "days_left": r.randint(1, 20), "top_merchant": r.choice(W.merchants_for(c.region)).name}
        en = {"direct": f"You're {sig['over_by']} over your {_cat(c, cat)} budget ({sig['spent']} of {sig['limit']}) with {sig['days_left']} days left. Pause {sig['top_merchant']} until the 1st.",
              "gentle": f"Heads up: {_cat(c, cat)} is at {sig['spent']}, {sig['over_by']} past your {sig['limit']} budget. Maybe skip {sig['top_merchant']} for the next {sig['days_left']} days?",
              "blunt": f"{_cat(c, cat).capitalize()} budget blown: {sig['spent']} vs {sig['limit']}. Most of it went to {sig['top_merchant']}. Stop for {sig['days_left']} days.",
              "playful": f"Your {_cat(c, cat)} budget waved the white flag: {sig['spent']} of {sig['limit']}. {sig['top_merchant']} can live without you for {sig['days_left']} days."}[tone]
        th = f"{_cat(c, cat)}เกินงบแล้ว {sig['over_by']} (ใช้ไป {sig['spent']} จากงบ {sig['limit']}) เหลืออีก {sig['days_left']} วัน ลองงด {sig['top_merchant']} ถึงต้นเดือนหน้า"
        return sig, en, th

    def budget_pace(self, c: Ctx, tone: str):
        r = c.r
        cat = r.choice(list(CAT_NAMES))
        lim = c.amt(5)
        spent = lim * r.randint(45, 85) // 100
        sig = {"type": "budget_pace", "category": cat, "limit": c.money(lim), "spent": c.money(spent),
               "projected": c.money(lim * r.randint(115, 190) // 100), "pct_of_month_elapsed": f"{r.randint(25, 60)}%"}
        en = {"direct": f"On pace for {sig['projected']} on {_cat(c, cat)} vs a {sig['limit']} budget; you've spent {sig['spent']} with {sig['pct_of_month_elapsed']} of the month gone. Ease off this week.",
              "gentle": f"{_cat(c, cat).capitalize()} is trending toward {sig['projected']} this month (budget {sig['limit']}). A lighter week would bring it back.",
              "blunt": f"At this rate {_cat(c, cat)} hits {sig['projected']}. Budget is {sig['limit']}. Cut back now.",
              "playful": f"Crystal ball says {_cat(c, cat)} lands at {sig['projected']} vs your {sig['limit']} budget. Plot twist available: slow down this week."}[tone]
        th = f"{_cat(c, cat)}มีแนวโน้มถึง {sig['projected']} เดือนนี้ (งบ {sig['limit']}) ตอนนี้ใช้ไป {sig['spent']} ลองลดลงสัปดาห์นี้"
        return sig, en, th

    def spike(self, c: Ctx, tone: str):
        r = c.r
        cat = r.choice(list(CAT_NAMES))
        avg, pct = c.amt(1), r.randint(40, 260)
        sig = {"type": "spike", "category": cat, "this_week": c.money(avg * (100 + pct) // 100), "rolling_avg_week": c.money(avg),
               "delta_pct": f"+{pct}%", "driver": r.choice(W.merchants_for(c.region)).name, "driver_count": r.randint(3, 12)}
        en = {"direct": f"{_cat(c, cat).capitalize()} is {sig['delta_pct']} vs your usual week: {sig['this_week']} vs {sig['rolling_avg_week']}, mostly {sig['driver_count']} orders at {sig['driver']}. Cap it at two more this week.",
              "gentle": f"This week's {_cat(c, cat)} ({sig['this_week']}) is {sig['delta_pct']} above your average of {sig['rolling_avg_week']}, mainly {sig['driver']}. Worth a slower weekend?",
              "blunt": f"{sig['driver_count']} times at {sig['driver']} this week. {_cat(c, cat).capitalize()} is {sig['delta_pct']} over normal ({sig['this_week']}). Knock it off.",
              "playful": f"{sig['driver']} must know you by name: {sig['driver_count']} visits, {_cat(c, cat)} {sig['delta_pct']} vs normal ({sig['this_week']}). Home-cooked night?"}[tone]
        th = f"สัปดาห์นี้{_cat(c, cat)} {sig['this_week']} สูงกว่าปกติ {sig['delta_pct']} (เฉลี่ย {sig['rolling_avg_week']}) ส่วนใหญ่จาก {sig['driver']} {sig['driver_count']} ครั้ง ลองจำกัดไว้อีกไม่เกิน 2 ครั้ง"
        return sig, en, th

    def sub_creep(self, c: Ctx, tone: str):
        r = c.r
        subs = r.sample([m.name for m in W.MERCHANTS if m.recurring], 3)
        before = c.amt(1)
        sig = {"type": "subscription_creep", "monthly_total": c.money(before + c.amt(0.5)), "six_months_ago": c.money(before),
               "new_since": subs[:2], "unused_hint": {"merchant": subs[2], "last_used_days": r.randint(30, 120)}}
        u = sig["unused_hint"]
        en = {"direct": f"Subscriptions now cost {sig['monthly_total']}/month, up from {sig['six_months_ago']} six months ago. You haven't used {u['merchant']} in {u['last_used_days']} days; cancel it.",
              "gentle": f"Your subscriptions add up to {sig['monthly_total']}/month (was {sig['six_months_ago']}). {u['merchant']} hasn't been used in {u['last_used_days']} days. Still need it?",
              "blunt": f"{sig['monthly_total']}/month on subscriptions. {u['merchant']}: unused {u['last_used_days']} days. Cancel it today.",
              "playful": f"Subscription pile is at {sig['monthly_total']}/month (from {sig['six_months_ago']}). {u['merchant']} hasn't seen you in {u['last_used_days']} days. Break up?"}[tone]
        th = f"ค่าสมาชิกรวม {sig['monthly_total']}/เดือน จากเดิม {sig['six_months_ago']} เมื่อ 6 เดือนก่อน {u['merchant']} ไม่ได้ใช้มา {u['last_used_days']} วัน แนะนำให้ยกเลิก"
        return sig, en, th

    def new_recurring(self, c: Ctx, tone: str):
        r = c.r
        m = r.choice([x for x in W.MERCHANTS if x.recurring])
        sig = {"type": "new_recurring", "merchant": m.name, "amount": c.money(c.amt(m.scale)), "first_seen": f"{c.last_month}-{r.randint(1, 28):02d}",
               "was_trial": r.random() < 0.5}
        trial = " after a free trial" if sig["was_trial"] else ""
        en = {"direct": f"New recurring charge: {m.name}, {sig['amount']}/month{trial}, first billed {sig['first_seen']}. Cancel now if you didn't mean to keep it.",
              "gentle": f"{m.name} started billing {sig['amount']}/month{trial} on {sig['first_seen']}. If that wasn't intended, now's a good time to cancel.",
              "blunt": f"{m.name} is charging you {sig['amount']} every month{trial}. Keep it or cancel it — decide today.",
              "playful": f"{m.name} moved in{trial}: {sig['amount']}/month since {sig['first_seen']}. Roommate or eviction?"}[tone]
        th = f"มีรายการรายเดือนใหม่: {m.name} {sig['amount']}/เดือน เริ่มเมื่อ {sig['first_seen']}" + (" หลังหมดช่วงทดลองใช้ฟรี" if sig["was_trial"] else "") + " ถ้าไม่ได้ตั้งใจสมัครให้ยกเลิกเลย"
        return sig, en, th

    def large_txn(self, c: Ctx, tone: str):
        r = c.r
        m = r.choice(W.merchants_for(c.region))
        sig = {"type": "large_transaction", "merchant": m.name, "amount": c.money(c.amt(8)), "times_typical": f"{r.choice([3, 4, 5, 6, 8])}x",
               "category": m.category}
        en = {"direct": f"{sig['amount']} at {m.name} is {sig['times_typical']} your typical {_cat(c, m.category)} purchase. If it's a one-off, tag it so your averages stay honest.",
              "gentle": f"Noticed a bigger one: {sig['amount']} at {m.name} ({sig['times_typical']} your usual). Tag it as a one-off if it was planned.",
              "blunt": f"{sig['amount']} at {m.name}. That's {sig['times_typical']} normal. Was that planned?",
              "playful": f"Big swipe: {sig['amount']} at {m.name}, {sig['times_typical']} your usual. Treat yourself, or tag it as a one-off?"}[tone]
        th = f"รายการใหญ่: {sig['amount']} ที่ {m.name} สูงกว่าปกติ {sig['times_typical']} ถ้าเป็นรายจ่ายครั้งเดียวให้แท็กไว้"
        return sig, en, th

    def low_balance(self, c: Ctx, tone: str):
        r = c.r
        bal = c.amt(2)
        sig = {"type": "low_balance_projection", "account": f"x{r.randrange(1000, 9999)}", "balance": c.money(bal),
               "upcoming_bills": c.money(bal + c.amt(2)), "next_income_in_days": r.randint(3, 14)}
        en = {"direct": f"Account {sig['account']} has {sig['balance']} but {sig['upcoming_bills']} in bills are due before payday in {sig['next_income_in_days']} days. Move money in or hold off on spending.",
              "gentle": f"Bills of {sig['upcoming_bills']} are coming before payday ({sig['next_income_in_days']} days) and {sig['account']} holds {sig['balance']}. A top-up would avoid fees.",
              "blunt": f"{sig['account']}: {sig['balance']} left, {sig['upcoming_bills']} in bills due. Payday is {sig['next_income_in_days']} days out. Stop spending.",
              "playful": f"{sig['account']} is running on fumes: {sig['balance']} vs {sig['upcoming_bills']} in bills, payday in {sig['next_income_in_days']} days. Top-up time?"}[tone]
        th = f"บัญชี {sig['account']} เหลือ {sig['balance']} แต่มีบิล {sig['upcoming_bills']} ต้องจ่ายก่อนเงินเดือนเข้าใน {sig['next_income_in_days']} วัน โอนเงินเข้าหรือชะลอการใช้จ่าย"
        return sig, en, th
