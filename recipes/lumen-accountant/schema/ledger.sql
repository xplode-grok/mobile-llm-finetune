-- Local SQLite ledger (on device). Amounts are integer minor units; sign: debit < 0, credit > 0.
PRAGMA foreign_keys = ON;

CREATE TABLE accounts (
  id            INTEGER PRIMARY KEY,
  institution   TEXT NOT NULL,
  name          TEXT NOT NULL,
  kind          TEXT NOT NULL CHECK (kind IN ('checking','savings','credit_card','wallet','investment')),
  currency      TEXT NOT NULL,
  last4         TEXT
);

CREATE TABLE transactions (
  id                 INTEGER PRIMARY KEY,
  account_id         INTEGER REFERENCES accounts(id),
  ts                 TEXT NOT NULL,              -- ISO-8601 local time
  date               TEXT NOT NULL,              -- YYYY-MM-DD
  month              TEXT NOT NULL,              -- YYYY-MM
  type               TEXT NOT NULL,
  status             TEXT NOT NULL DEFAULT 'posted',
  amount_minor       INTEGER NOT NULL,           -- in txn currency, signed
  currency           TEXT NOT NULL,
  amount_home_minor  INTEGER NOT NULL,           -- converted by code at ingest, signed
  merchant           TEXT,                       -- clean name (categorizer)
  merchant_raw       TEXT,
  counterparty       TEXT,
  category           TEXT NOT NULL DEFAULT 'other',
  is_recurring       INTEGER NOT NULL DEFAULT 0,
  source             TEXT,                       -- sms|push|pdf_statement|csv|manual
  dedupe_key         TEXT UNIQUE                 -- alert/statement reconciliation
);
CREATE INDEX ix_txn_month_cat ON transactions(month, category);
CREATE INDEX ix_txn_merchant ON transactions(merchant);

CREATE TABLE budgets (
  id            INTEGER PRIMARY KEY,
  category      TEXT NOT NULL UNIQUE,
  limit_minor   INTEGER NOT NULL,                -- home currency, per month
  currency      TEXT NOT NULL
);

-- Spending: posted+pending debits, excluding transfers/card payments; amounts positive.
CREATE VIEW v_spending AS
SELECT id, account_id, ts, date, month, merchant, category, status,
       -amount_home_minor AS amount_home_minor
FROM transactions
WHERE amount_home_minor < 0
  AND status IN ('posted','pending')
  AND type NOT IN ('transfer_out','card_payment');

CREATE VIEW v_income AS
SELECT id, account_id, ts, date, month, counterparty, category, type, amount_home_minor
FROM transactions
WHERE amount_home_minor > 0 AND status = 'posted'
  AND type IN ('salary','interest','deposit','transfer_in');
