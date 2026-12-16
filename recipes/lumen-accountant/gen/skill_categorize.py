"""Skill 2: raw merchant descriptors -> clean merchant + category."""
from __future__ import annotations

import random

from . import world as W
from .common import example, jdump, prompt

REGIONS = ["TH", "TH", "TH", "US", "GB", "DE", "SG", "JP"]
USER_RULE_TEMPLATES = [
    ("{name} is always business_expense", "business_expense"),
    ("Treat {name} as travel", "travel"),
    ("{name} = gifts_donations (it's for my mom)", "gifts_donations"),
    ("จัด {name} เป็น business_expense", "business_expense"),
]


class CategorizeGen:
    def __init__(self, rng: random.Random, cfg: dict, split: str):
        self.rng, self.cfg = rng, cfg

    def make(self) -> dict:
        r = self.rng
        region = r.choice(REGIONS)
        pool = W.merchants_for(region)
        n = r.randint(1, self.cfg.get("max_items", 10))
        items, gold = [], []
        rules = []
        override = None
        if r.random() < self.cfg.get("user_rule_rate", 0.2):
            m = r.choice(pool)
            tpl, cat = r.choice(USER_RULE_TEMPLATES)
            override = (m.name, cat)
            rules.append(tpl.format(name=m.name))
        noise = self.cfg.get("ocr_rate", 0.03) if r.random() < 0.3 else 0.0
        for i in range(n):
            if r.random() < self.cfg.get("ambiguous_rate", 0.08):
                raw = r.choice(W.AMBIGUOUS_RAWS).format(n=r.randrange(100, 99999))
                items.append({"i": i, "raw": raw})
                gold.append({"i": i, "merchant": "unknown", "category": "other", "needs_review": True})
                continue
            m = override and r.random() < 0.4 and next(x for x in pool if x.name == override[0]) or r.choice(pool)
            raw = W.ocr_noise(r, W.raw_descriptor(r, m, region), noise)
            item = {"i": i, "raw": raw}
            if r.random() < 0.5:
                item["dir"] = "credit" if m.category.startswith("income") else "debit"
            items.append(item)
            cat = override[1] if override and m.name == override[0] else m.category
            gold.append({"i": i, "merchant": m.name, "category": cat})
        sys = prompt("categorize", categories=",".join(W.CATEGORIES))
        user = (("User rules:\n- " + "\n- ".join(rules) + "\n") if rules else "") + "Items:\n" + jdump(items)
        msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user},
                {"role": "assistant", "content": jdump({"items": gold})}]
        return example("categorize", msgs, region=region, has_user_rule=bool(rules), n_items=n)
