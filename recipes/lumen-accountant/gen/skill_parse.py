"""Skill 1: messy statement / alert text -> transaction JSON."""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta

from . import world as W
from .common import example, jdump, prompt

DEBIT = {"purchase", "transfer_out", "withdrawal", "fee", "fx_fee", "bill_payment", "installment"}
CREDIT = {"refund", "reversal", "transfer_in", "deposit", "salary", "interest", "card_payment"}


@dataclass(frozen=True)
class Bank:
    name: str
    short: str
    region: str
    currency: str
    langs: tuple[str, ...]          # alert languages
    date_styles: tuple[str, ...]
    amount_style: str               # en | de | plain
    money_how: tuple[str, ...]
    holdout: bool = False


BANKS = [
    Bank("Siam Lotus Bank", "SLB", "TH", "THB", ("th", "en"), ("th_be2", "dmy_slash2", "th_mon"), "en", ("thai", "thai_short", "bare", "code_pre")),
    Bank("Krung Nara Bank", "KNB", "TH", "THB", ("th", "en"), ("dmy_slash", "th_be", "d_mon"), "en", ("code_pre", "thai", "bare")),
    Bank("Chao Phraya Card", "CPCard", "TH", "THB", ("en",), ("dmy_slash2", "d_mon"), "en", ("code_pre", "sym_pre")),
    Bank("Lotus Pay", "LotusPay", "TH", "THB", ("th",), ("th_mon", "th_be2"), "en", ("thai", "sym_pre")),
    Bank("Northwind Bank", "Northwind", "US", "USD", ("en",), ("mdy_slash", "mon_d", "mdy_short"), "en", ("sym_pre",)),
    Bank("Harbor & Pine CU", "HPCU", "US", "USD", ("en",), ("mdy_slash", "mon_d"), "en", ("sym_pre", "code_pre")),
    Bank("Albion Mutual", "Albion", "GB", "GBP", ("en",), ("dmy_slash", "d_mon"), "en", ("sym_pre",)),
    Bank("Rhein Sparbank", "RheinSpk", "DE", "EUR", ("de",), ("de", "de_long"), "de", ("code_post", "sym_pre")),
    Bank("Merlion Digital", "Merlion", "SG", "SGD", ("en",), ("d_mon", "dmy_slash"), "en", ("code_pre", "sym_pre")),
    Bank("Sakura Trust", "Sakura", "JP", "JPY", ("en",), ("jp", "mon_d"), "en", ("sym_pre", "code_post")),
    # held out of train; only appear in the eval split
    Bank("Andaman Bank", "ADB", "TH", "THB", ("th", "en"), ("th_be2", "dmy_slash"), "en", ("thai", "code_pre"), holdout=True),
    Bank("Maple Ridge Bank", "MapleRidge", "CA", "CAD", ("en",), ("iso", "mon_d"), "en", ("sym_pre", "code_pre"), holdout=True),
]

# --- alert templates: {B} bank short, {amt}, {m} merchant, {d} date, {t} time, {a} acct, {bal}, {cp}, {orig}, {fee}, {k}/{N}
T = {
    "en": {
        "purchase": [
            "{B}: Card x{a} spent {amt} at {m} on {d} {t}. Avail bal {bal}.",
            "[{B}] Purchase {amt} @ {m} {d} {t} card ending {a}",
            "You spent {amt} at {m} with your {B} card ending in {a} on {d}.",
            "{B} Alert: Txn of {amt} at {m} on card *{a}, {d} {t}. Not you? Call us.",
        ],
        "purchase_pending": [
            "{B} Alert: A charge of {amt} was authorized at {m}. Card *{a}. Pending.",
            "{B}\n{amt} at {m}\nCard ••{a} · Pending",
        ],
        "purchase_fx": [
            "{B}: Card x{a} spent {orig} ({amt}) at {m} on {d}. Incl. foreign txn fee {fee}.",
            "[{B}] {m} {orig} = {amt} (fee {fee}) card {a} {d} {t}",
        ],
        "declined": [
            "{B}: Transaction of {amt} at {m} was DECLINED on card x{a}. Insufficient funds.",
            "[{B}] Declined: {amt} @ {m} {d} {t} card *{a}",
        ],
        "refund": [
            "{B}: Refund of {amt} from {m} credited to card x{a} on {d}.",
            "[{B}] Credit {amt} REFUND {m} card ending {a} {d}",
        ],
        "reversal": ["{B}: Reversal of {amt} at {m} on card x{a}. Authorization released."],
        "transfer_in": [
            "{B}: {amt} received from {cp} to a/c x{a} {d} {t}. Bal {bal}",
            "[{B}] Incoming transfer {amt} from {cp} on {d}. Acct *{a}.",
        ],
        "transfer_out": [
            "{B}: Transfer {amt} to {cp} from a/c x{a} successful {d} {t}. Bal {bal}",
            "[{B}] You sent {amt} to {cp} on {d} {t}. Ref {ref}",
        ],
        "withdrawal": ["{B}: ATM withdrawal {amt} a/c x{a} {d} {t} Bal {bal}"],
        "salary": ["{B}: Salary credit {amt} from {cp} to a/c x{a} on {d}. Bal {bal}"],
        "bill_payment": ["{B}: Bill payment {amt} to {m} from a/c x{a} on {d} {t}. Ref {ref}"],
        "fee": ["{B}: Annual card fee {amt} charged to card x{a} on {d}.", "{B}: Overseas ATM fee {amt} charged to a/c x{a} {d}."],
        "interest": ["{B}: Interest {amt} credited to a/c x{a} on {d}."],
        "installment": ["{B}: Installment {k}/{N} of {amt} for {m} billed to card x{a} on {d}."],
        "split": ["{B}: {m} paid on {d} {t}: {amt} from card x{a} + {amt2} from {B} wallet x{a2}."],
    },
    "th": {
        "purchase": [
            "บัญชี x{a} ถูกหัก {amt} ที่ {m} {d} {t} คงเหลือ {bal}",
            "{B}: ใช้จ่ายบัตร x{a} {amt} ร้าน {m} วันที่ {d} เวลา {t}น.",
            "{B} แจ้งรายการ: ชำระ {amt} ที่ {m} บัตรลงท้าย {a} {d} {t}",
        ],
        "purchase_pending": ["รายการใช้จ่าย {amt} บัตร *{a} ที่ {m} รอดำเนินการ"],
        "purchase_fx": ["{B}: ใช้จ่ายต่างประเทศ {orig} ({amt}) ที่ {m} บัตร x{a} {d} รวมค่าธรรมเนียม {fee}"],
        "declined": ["{B}: รายการ {amt} ที่ {m} ถูกปฏิเสธ บัตร x{a} {d} {t}"],
        "refund": ["คืนเงิน {amt} จาก {m} เข้าบัตร x{a} {d}"],
        "reversal": ["{B}: ยกเลิกรายการ {amt} ที่ {m} บัตร x{a} คืนวงเงินแล้ว"],
        "transfer_in": [
            "เงินเข้า {amt} จาก {cp} เข้าบัญชี x{a} {d} {t} คงเหลือ {bal}",
            "พร้อมเพย์: รับเงิน {amt} จาก {cp} {d} {t}",
        ],
        "transfer_out": [
            "โอนเงิน {amt} ไปยัง {cp} จากบัญชี x{a} สำเร็จ {d} {t} คงเหลือ {bal}",
            "{B}: โอนออก {amt} ให้ {cp} {d} {t} อ้างอิง {ref}",
        ],
        "withdrawal": ["ถอนเงินสด {amt} ATM บัญชี x{a} {d} {t} คงเหลือ {bal}"],
        "salary": ["เงินเดือนเข้า {amt} จาก {cp} บัญชี x{a} {d} คงเหลือ {bal}"],
        "bill_payment": ["{B}: ชำระค่าบริการ {m} {amt} จากบัญชี x{a} {d} {t} อ้างอิง {ref}"],
        "fee": ["{B}: ค่าธรรมเนียมรายปี {amt} บัตร x{a} {d}"],
        "interest": ["{B}: ดอกเบี้ยเข้า {amt} บัญชี x{a} {d}"],
        "installment": ["{B}: ผ่อนชำระงวดที่ {k}/{N} {amt} {m} บัตร x{a} {d}"],
        "split": ["{B}: ชำระ {m} {d} {t}: บัตร x{a} {amt} + วอลเล็ท x{a2} {amt2}"],
    },
    "de": {
        "purchase": ["{B}: Kartenzahlung {amt} bei {m} am {d} um {t}. Karte ...{a}", "{B}: Sie haben {amt} bei {m} bezahlt ({d}, {t}). Kontostand {bal}"],
        "purchase_pending": ["{B}: Vorgemerkt: {amt} bei {m}, Karte ...{a}"],
        "purchase_fx": ["{B}: Kartenzahlung {orig} ({amt}) bei {m} am {d}, inkl. Auslandsentgelt {fee}. Karte ...{a}"],
        "declined": ["{B}: Zahlung {amt} bei {m} abgelehnt. Karte ...{a}"],
        "refund": ["{B}: Rückerstattung {amt} von {m} am {d}. Karte ...{a}"],
        "reversal": ["{B}: Vormerkung {amt} bei {m} storniert. Karte ...{a}"],
        "transfer_in": ["{B}: Gutschrift {amt} von {cp} am {d}. Konto ...{a}. Kontostand {bal}"],
        "transfer_out": ["{B}: Überweisung {amt} an {cp} am {d} ausgeführt. Konto ...{a}"],
        "withdrawal": ["{B}: Bargeldauszahlung {amt} am {d} um {t}. Konto ...{a}"],
        "salary": ["{B}: Gehalt {amt} von {cp} am {d} gutgeschrieben. Kontostand {bal}"],
        "bill_payment": ["{B}: Lastschrift {amt} an {m} am {d}. Konto ...{a}"],
        "fee": ["{B}: Kontoführungsentgelt {amt} am {d}. Konto ...{a}"],
        "interest": ["{B}: Zinsgutschrift {amt} am {d}. Konto ...{a}"],
        "installment": ["{B}: Rate {k}/{N} {amt} für {m} am {d}. Karte ...{a}"],
        "split": ["{B}: {m} am {d}: {amt} Karte ...{a} + {amt2} Wallet ...{a2}"],
    },
}
NON_TXN = {
    "en": [
        ("otp", "Your {B} OTP is {otp}. Do not share it with anyone. Ref: {ref}"),
        ("otp", "{otp} is your {B} verification code. It expires in 5 minutes."),
        ("promo", "{B}: Spend {amt} at {m} this weekend and get {amt2} cashback! T&C apply."),
        ("promo", "[{B}] Your card is eligible for 0% installment up to 10 months. Reply STOP to opt out."),
        ("security", "{B}: New login to your app on iPhone at {t}. If this wasn't you, call us now."),
        ("info", "{B}: Your e-statement for {mon} is ready. Total due {amt}, due {d}."),
    ],
    "th": [
        ("otp", "รหัส OTP คือ {otp} (Ref: {ref}) ห้ามบอกรหัสนี้แก่ผู้อื่น"),
        ("promo", "{B}: ช้อปครบ {amt} ที่ {m} รับเครดิตเงินคืน {amt2} วันนี้เท่านั้น"),
        ("security", "{B}: มีการเข้าสู่ระบบแอปจากอุปกรณ์ใหม่ เวลา {t} หากไม่ใช่คุณโปรดติดต่อธนาคาร"),
        ("info", "{B}: ใบแจ้งยอดเดือน{mon}พร้อมแล้ว ยอดที่ต้องชำระ {amt} ครบกำหนด {d}"),
    ],
    "de": [
        ("otp", "{B}: Ihre TAN lautet {otp}. Geben Sie sie niemals weiter."),
        ("info", "{B}: Ihr Kontoauszug {mon} ist verfügbar."),
    ],
}

KIND_CATS = {"bill_payment": ("utilities", "telecom", "insurance", "housing_rent"),
             "installment": ("shopping", "travel", "education", "health_medical")}
BASE = datetime(2026, 1, 1)
TZ = {"TH": "+07:00", "US": "-08:00", "GB": "+00:00", "DE": "+01:00", "SG": "+08:00", "JP": "+09:00", "CA": "-05:00"}


def _direction(tp: str) -> str:
    return "debit" if tp in DEBIT else "credit"


class ParseGen:
    def __init__(self, rng: random.Random, cfg: dict, split: str):
        self.rng = rng
        self.cfg = cfg
        self.split = split
        # held-out banks (unseen formats/currency) appear only in the test split
        self.banks = BANKS if split == "test" else [b for b in BANKS if not b.holdout]
        self.sys = prompt("parse")

    # ------------------------------------------------------------------ helpers
    def _bank(self) -> Bank:
        return self.rng.choice(self.banks)

    def _m(self, bank: Bank, minor: int, cur: str | None = None) -> str:
        cur = cur or bank.currency
        how = self.rng.choice(bank.money_how)
        style = bank.amount_style if cur == bank.currency else "en"
        return W.money(self.rng, minor, cur, style, how)

    def _merchant(self, bank: Bank, online: bool = False, cats: tuple[str, ...] = ()):
        pool = W.merchants_for(bank.region)
        if online:  # cross-border charges come from global merchants
            pool = [m for m in W.MERCHANTS if "*" in m.regions] or pool
        if cats:
            pool = [m for m in pool if m.category in cats] or pool
        m = self.rng.choice(pool)
        return m, W.raw_descriptor(self.rng, m, bank.region)

    def _cp(self, bank: Bank) -> str:
        return self.rng.choice(W.THAI_NAMES if bank.region == "TH" else W.WEST_NAMES)

    # ------------------------------------------------------------------ alerts
    def alert(self) -> dict:
        r, bank = self.rng, self._bank()
        lang = r.choice(bank.langs)
        dt = W.rand_dt(r, BASE, 330)
        recv = dt + timedelta(seconds=r.randrange(5, 240))
        src = r.choice(["sms", "push"])

        if r.random() < self.cfg.get("non_txn_rate", 0.12):
            kind, tpl = r.choice(NON_TXN[lang])
            m, raw = self._merchant(bank)
            text = tpl.format(B=bank.short, otp=f"{r.randrange(10**5, 10**6)}", ref="".join(r.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=4)),
                              amt=self._m(bank, W.rand_minor(r, bank.currency, 2)), amt2=self._m(bank, W.rand_minor(r, bank.currency, 0.2)),
                              m=raw, t=dt.strftime("%H:%M"), d=W.fmt_date(dt + timedelta(days=20), r.choice(bank.date_styles)),
                              mon=W.TH_MONTHS[dt.month - 1] if lang == "th" else W.EN_MONTHS[dt.month - 1])
            gold = {"transactions": [], "ignored": kind}
            return self._wrap(bank, src, recv, text, gold, "alert_non_txn", lang)

        weights = self.cfg.get("alert_type_weights")
        kinds, wts = zip(*weights.items())
        kind = r.choices(kinds, wts)[0]
        tpls = T[lang].get(kind) or T["en"][kind]
        tpl = r.choice(tpls)

        acct = f"{r.randrange(0, 10000):04d}"
        if r.random() < 0.3:
            acct = acct[-3:]
        m, raw = self._merchant(bank, online=(kind == "purchase_fx"), cats=KIND_CATS.get(kind, ()))
        cur = bank.currency
        amount = W.rand_minor(r, cur, m.scale if kind.startswith("purchase") or kind in ("refund", "declined", "reversal") else 1)
        tp = {"purchase": "purchase", "purchase_pending": "purchase", "purchase_fx": "purchase", "declined": "purchase", "split": "purchase"}.get(kind, kind)
        if kind == "salary":
            amount = W.rand_minor(r, cur, 12)
        status = {"purchase_pending": "pending", "declined": "declined", "reversal": "reversed"}.get(kind, "posted")
        bal = W.rand_minor(r, cur, 8) + amount
        date_style = r.choice(bank.date_styles)
        vals = dict(B=bank.short if r.random() < 0.7 else bank.name, a=acct, m=raw, t=dt.strftime("%H:%M"),
                    d=W.fmt_date(dt, date_style), cp=self._cp(bank),
                    ref=f"{r.randrange(10**7, 10**9)}", k=None, N=None)
        amt_s = self._m(bank, amount)
        bal_s = self._m(bank, bal)
        txn = {"date": dt.strftime("%Y-%m-%d"), "time": dt.strftime("%H:%M"), "type": tp, "direction": _direction(tp),
               "status": status, "amount": W.canon(amount, cur), "currency": cur}
        if tp in ("purchase", "refund", "reversal", "bill_payment", "installment"):
            txn["merchant_raw"] = raw
        if tp in ("transfer_in", "transfer_out", "salary"):
            vals["cp"] = r.choice(["ACME CO LTD", "BLUEWAVE TECH", "SIAM DIGITAL CO"]) if tp == "salary" else vals["cp"]
            txn["counterparty"] = vals["cp"]
        txn["account"] = acct
        extra = []
        if kind == "purchase_fx":
            fx_cur = r.choice([c for c in ("USD", "EUR", "JPY", "GBP", "SGD") if c != cur])
            orig = W.rand_minor(r, fx_cur, m.scale)
            amount = W.fx_convert(orig, fx_cur, cur, r)
            fee = max(1, amount * r.choice([15, 20, 25, 30]) // 1000)
            amount += fee  # billed amount includes the fee
            amt_s = self._m(bank, amount)
            txn["amount"] = W.canon(amount, cur)
            vals.update(orig=W.money(r, orig, fx_cur, "en", r.choice(["code_pre", "code_post"])), fee=self._m(bank, fee))
            txn.update(original_amount=W.canon(orig, fx_cur), original_currency=fx_cur, fee=W.canon(fee, cur))
        if kind == "installment":
            N = r.choice([3, 4, 6, 10, 12])
            k = r.randrange(1, N + 1)
            vals.update(k=k, N=N)
            txn["installment"] = {"n": k, "of": N}
        if kind == "split":
            amount2 = W.rand_minor(r, cur, m.scale)
            a2 = f"{r.randrange(0, 10000):04d}"
            vals.update(amt2=self._m(bank, amount2), a2=a2)
            t2 = {k2: v for k2, v in txn.items() if k2 not in ("account", "amount")}
            t2.update(amount=W.canon(amount2, cur), account=a2)
            extra.append(t2)
        if "{ref}" in tpl:
            txn["reference"] = vals["ref"]
        if "{bal}" in tpl:
            txn["balance_after"] = W.canon(bal, cur)
        if "{t}" not in tpl:
            txn.pop("time")
        if "{d}" not in tpl:
            # no date in text: the app knows the notification time, so use received_at's date
            txn["date"] = recv.strftime("%Y-%m-%d")
        if "{a}" not in tpl:
            txn.pop("account")
        text = tpl.format(amt=amt_s, bal=bal_s, **vals)
        if src == "push" and r.random() < 0.5:
            text = f"{bank.name}\n{text}"
        # SMS truncation: drop trailing balance clause occasionally
        if "balance_after" in txn and r.random() < self.cfg.get("truncate_rate", 0.05):
            text = text[:text.rfind(bal_s)].rstrip() + "…"
            txn.pop("balance_after")
        gold = {"transactions": [txn] + extra}
        return self._wrap(bank, src, recv, text, gold, f"alert_{kind}", lang)

    # ------------------------------------------------------------------ statements
    def statement(self) -> dict:
        r, bank = self.rng, self._bank()
        cur = bank.currency
        is_card = r.random() < 0.5
        n = r.randint(3, self.cfg.get("max_statement_rows", 8))
        start = W.rand_dt(r, BASE, 300).replace(hour=0, minute=0)
        style = r.choice(["dmy_slash", "d_mon", "dmy_slash2", "iso"] if bank.region != "US" else ["mdy_slash", "mon_d"])
        noise = self.cfg.get("ocr_rate", 0.03) if r.random() < 0.6 else 0.0
        bal = W.rand_minor(r, cur, 20)
        has_bal = (not is_card) and r.random() < 0.7
        rows, gold = [], []
        dt = start
        for _ in range(n):
            dt = dt + timedelta(days=r.randrange(0, 4))
            roll = r.random()
            if roll < 0.55:
                tp = "purchase"
            elif roll < 0.65:
                tp = "refund"
            elif roll < 0.75:
                tp = "card_payment" if is_card else "transfer_in"
            elif roll < 0.85:
                tp = "fee" if is_card else "transfer_out"
            else:
                tp = "purchase_fx"
            m, raw = self._merchant(bank, online=(tp == "purchase_fx"))
            raw = W.ocr_noise(r, raw, noise)  # gold merchant_raw = descriptor as printed
            amt = W.rand_minor(r, cur, m.scale)
            txn = {"date": dt.strftime("%Y-%m-%d"), "status": "posted", "currency": cur}
            desc = raw
            if tp == "refund":
                desc = f"REFUND {raw}" if r.random() < 0.5 else f"{raw} CREDIT"
            elif tp == "card_payment":
                desc = r.choice(["PAYMENT - THANK YOU", "PAYMENT RECEIVED", "AUTOPAY PAYMENT"])
            elif tp == "fee":
                desc = r.choice(["ANNUAL FEE", "LATE PAYMENT FEE", "CASH ADVANCE FEE"])
            elif tp in ("transfer_in", "transfer_out"):
                cp = self._cp(bank)
                desc = f"{'TRF FROM' if tp == 'transfer_in' else 'TRF TO'} {cp}"
                txn["counterparty"] = cp
            real_tp = "purchase" if tp == "purchase_fx" else tp
            txn.update(type=real_tp, direction=_direction(real_tp), amount=W.canon(amt, cur))
            if real_tp in ("purchase", "refund"):
                txn["merchant_raw"] = raw
            if tp == "purchase_fx":
                fx = r.choice([c for c in ("USD", "EUR", "JPY", "GBP") if c != cur])
                orig = W.rand_minor(r, fx, m.scale)
                amt = W.fx_convert(orig, fx, cur, r)
                desc = f"{raw} {fx} {W.fmt_amount(orig, fx, 'en')}"
                txn.update(amount=W.canon(amt, cur), original_amount=W.canon(orig, fx), original_currency=fx)
            bal = bal - amt if txn["direction"] == "debit" else bal + amt
            amt_s = W.ocr_amount(r, W.fmt_amount(amt, cur, bank.amount_style), noise * 3)
            if txn["direction"] == "credit":
                amt_s = r.choice([f"{amt_s} CR", f"-{amt_s}", f"({amt_s})"]) if is_card else amt_s
            line = [W.fmt_date(dt, style), desc]
            if has_bal:
                if txn["direction"] == "debit":
                    line += [amt_s, "", W.fmt_amount(bal, cur, bank.amount_style)]
                else:
                    line += ["", amt_s, W.fmt_amount(bal, cur, bank.amount_style)]
                txn["balance_after"] = W.canon(bal, cur)
            else:
                line.append(amt_s)
            rows.append(line)
            gold.append(txn)
            if tp == "purchase_fx" and r.random() < 0.6:
                fee = max(1, amt * 25 // 1000)
                rows.append([W.fmt_date(dt, style), W.ocr_noise(r, "FOREIGN TXN FEE", noise), W.fmt_amount(fee, cur, bank.amount_style)] + (["", W.fmt_amount(bal - fee, cur, bank.amount_style)] if has_bal else []))
                bal -= fee
                g = {"date": dt.strftime("%Y-%m-%d"), "status": "posted", "currency": cur, "type": "fx_fee", "direction": "debit", "amount": W.canon(fee, cur)}
                if has_bal:
                    g["balance_after"] = W.canon(bal, cur)
                gold.append(g)
        hdr_cols = ["Date", "Description"] + (["Withdrawal", "Deposit", "Balance"] if has_bal else [f"Amount ({cur})"])
        sep = r.choice(["  ", "   ", " | ", "\t"])
        header = [f"{bank.name.upper()}  {'CREDIT CARD STATEMENT' if is_card else 'ACCOUNT STATEMENT'}", f"Currency: {cur}"]
        if r.random() < 0.5:
            header.append(f"Page {r.randint(1, 4)} of {r.randint(4, 6)}")
        lines = header + [sep.join(hdr_cols)] + [sep.join(c for c in row) for row in rows]
        if r.random() < 0.3:
            lines.append(W.ocr_noise(r, "*** Continued on next page ***", noise))
        text = "\n".join(W.ocr_noise(r, l, noise / 3) if i < len(header) else l for i, l in enumerate(lines))
        recv = start + timedelta(days=35)
        return self._wrap(bank, "pdf_statement", recv, text, {"transactions": gold}, "statement", "en", noisy=noise > 0)

    def csv(self) -> dict:
        r, bank = self.rng, self._bank()
        cur = bank.currency
        dialect = r.choice(["signed", "debit_credit", "de"] if bank.region == "DE" else ["signed", "debit_credit", "status"])
        dsep = ";" if dialect == "de" else ","
        style = "de" if dialect == "de" else "iso" if r.random() < 0.5 else ("mdy_slash" if bank.region == "US" else "dmy_slash")
        hdr = {"signed": ["Date", "Description", "Amount", "Currency"],
               "debit_credit": ["Txn Date", "Details", "Debit", "Credit", "Balance"],
               "status": ["Date", "Merchant", "Amount", "Status"],
               "de": ["Buchungstag", "Empfänger/Zahlungspflichtiger", "Betrag (EUR)", "Status"]}[dialect]
        rows, gold = [dsep.join(hdr)], []
        dt = W.rand_dt(r, BASE, 300)
        bal = W.rand_minor(r, cur, 20)
        for _ in range(r.randint(2, 7)):
            dt += timedelta(days=r.randrange(0, 3))
            tp = r.choices(["purchase", "refund", "transfer_in", "transfer_out"], [0.7, 0.1, 0.1, 0.1])[0]
            m, raw = self._merchant(bank)
            amt = W.rand_minor(r, cur, m.scale if tp in ("purchase", "refund") else 3)
            dirn = _direction(tp)
            desc = raw if tp in ("purchase", "refund") else (("TRANSFER FROM " if tp == "transfer_in" else "TRANSFER TO ") + self._cp(bank))
            if tp == "refund":
                desc = "REFUND " + raw
            txn = {"date": dt.strftime("%Y-%m-%d"), "type": tp, "direction": dirn, "amount": W.canon(amt, cur), "currency": cur, "status": "posted"}
            if tp in ("purchase", "refund"):
                txn["merchant_raw"] = raw
            else:
                txn["counterparty"] = desc.split(" ", 2)[2]
            fmt = W.fmt_amount(amt, cur, "de" if dialect == "de" else "plain")
            d = W.fmt_date(dt, style)
            quoted = f'"{desc}"' if dsep in desc or r.random() < 0.3 else desc
            if dialect == "signed":
                rows.append(dsep.join([d, quoted, ("-" if dirn == "debit" else "") + fmt, cur]))
            elif dialect == "debit_credit":
                bal = bal - amt if dirn == "debit" else bal + amt
                rows.append(dsep.join([d, quoted, fmt if dirn == "debit" else "", fmt if dirn == "credit" else "", W.fmt_amount(bal, cur, "plain")]))
                txn["balance_after"] = W.canon(bal, cur)
            else:
                st = r.choices(["Posted", "Pending"], [0.8, 0.2])[0] if dialect == "status" else r.choices(["Gebucht", "Vorgemerkt"], [0.8, 0.2])[0]
                txn["status"] = "posted" if st in ("Posted", "Gebucht") else "pending"
                rows.append(dsep.join([d, quoted, ("-" if dirn == "debit" else "") + fmt, st]))
            gold.append(txn)
        recv = dt + timedelta(days=1)
        return self._wrap(bank, "csv", recv, "\n".join(rows), {"transactions": gold}, f"csv_{dialect}", "en")

    # ------------------------------------------------------------------ wrap
    def _wrap(self, bank: Bank, src: str, recv: datetime, text: str, gold: dict, variant: str, lang: str, noisy: bool = False) -> dict:
        tz = TZ.get(bank.region, "+00:00")
        user = f"source: {src}\nsender: {bank.name}\nreceived_at: {recv.strftime('%Y-%m-%dT%H:%M:%S')}{tz}\ndefault_currency: {bank.currency}\n---\n{text}"
        msgs = [{"role": "system", "content": self.sys}, {"role": "user", "content": user},
                {"role": "assistant", "content": jdump(gold)}]
        return example("parse", msgs, variant=variant, bank=bank.name, lang=lang, holdout_bank=bank.holdout, ocr_noise=noisy)

    def make(self) -> dict:
        mix = self.cfg.get("source_mix", {"alert": 0.6, "statement": 0.25, "csv": 0.15})
        k = self.rng.choices(list(mix), list(mix.values()))[0]
        return getattr(self, k)()
