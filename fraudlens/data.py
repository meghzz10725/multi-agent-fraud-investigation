"""Seeded artificial transaction stream. No real identities or payment data."""
from pathlib import Path
import sqlite3
from contextlib import closing
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DB = ART / "transactions.sqlite"
BASE_FEATURES = ["amount", "account_age_days", "prior_tx_count", "prior_mean_amount",
            "device_prior_accounts", "merchant_prior_count", "hour_sin", "hour_cos"]
FEATURES = BASE_FEATURES + ["device_new_to_account", "log_amount_ratio", "log_amount"]

def generate(n=6000, seed=42):
    if n < 1000:
        raise ValueError("Use at least 1000 transactions.")
    rng = np.random.default_rng(seed)
    n_accounts, n_merchants = 500, 80
    base_amount = rng.lognormal(4.0, .7, n_accounts)
    age = rng.integers(10, 1500, n_accounts)
    counts, sums, merchant_counts = {}, {}, {}
    device_accounts = {}
    records = []
    for i in range(n):
        a, m = int(rng.integers(n_accounts)), int(rng.integers(n_merchants))
        # Synthetic overlapping signal distributions, not an operational fraud model.
        label = int(rng.random() < .045)
        d = a if rng.random() < (.83 if not label else .38) else int(rng.integers(500, 560))
        amount = float(base_amount[a] * rng.lognormal(.65 if label else 0, .85))
        hour = int(rng.integers(24))
        count = counts.get(a, 0)
        others = device_accounts.get(d, set()) - {a}
        records.append(dict(tx_id=f"T{i:06d}", seq=i, account_id=f"A{a:04d}",
             merchant_id=f"M{m:03d}", device_id=f"D{d:04d}", amount=round(amount, 2),
             account_age_days=int(age[a]), prior_tx_count=count,
             prior_mean_amount=round(sums.get(a, 0)/max(count, 1), 2),
             device_prior_accounts=len(others), device_new_to_account=int(a not in device_accounts.get(d,set())),
             log_amount_ratio=float(np.log1p(amount)-np.log1p(sums.get(a,0)/max(count,1))) if count else 0.0,
             log_amount=float(np.log1p(amount)), merchant_prior_count=merchant_counts.get(m, 0),
             hour_sin=float(np.sin(hour * np.pi/12)), hour_cos=float(np.cos(hour * np.pi/12)),
             is_fraud=label))
        counts[a] = count + 1
        sums[a] = sums.get(a, 0) + amount
        merchant_counts[m] = merchant_counts.get(m, 0) + 1
        device_accounts.setdefault(d, set()).add(a)
    return pd.DataFrame(records)

def save_data(df):
    ART.mkdir(exist_ok=True)
    df.to_csv(ART / "transactions.csv", index=False)
    with closing(sqlite3.connect(DB)) as c, c:
        df.to_sql("transactions", c, if_exists="replace", index=False)
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS tx_idx ON transactions(tx_id)")
        c.execute("CREATE INDEX IF NOT EXISTS dev_seq_idx ON transactions(device_id, seq)")
        c.execute("CREATE INDEX IF NOT EXISTS seq_idx ON transactions(seq)")

def get_tx(tx_id):
    cols = ["tx_id", "seq", "account_id", "merchant_id", "device_id"] + FEATURES
    with closing(sqlite3.connect(DB)) as c, c:
        c.row_factory = sqlite3.Row
        row = c.execute(f"SELECT {','.join(cols)} FROM transactions WHERE tx_id=?", (tx_id,)).fetchone()
    if row is None:
        raise KeyError(tx_id)
    return dict(row)

def history(tx):
    """Only earlier events; never return retrospective fraud labels."""
    with closing(sqlite3.connect(DB)) as c, c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute(
            """SELECT tx_id, account_id, merchant_id, device_id, seq FROM transactions
            WHERE seq < ? AND (device_id = ? OR account_id = ?) ORDER BY seq""",
            (tx["seq"], tx["device_id"], tx["account_id"]))]

def list_cases(limit=30, offset=0, search=""):
    with closing(sqlite3.connect(DB)) as c, c:
        c.row_factory=sqlite3.Row
        q=search.upper()+"%"
        return [dict(r) for r in c.execute("""SELECT tx_id,seq,account_id,merchant_id,device_id,amount
          FROM transactions WHERE (tx_id LIKE ? OR account_id LIKE ?) ORDER BY seq DESC LIMIT ? OFFSET ?""",
          (q,q,limit,offset))]
