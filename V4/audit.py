"""Audit of the original prototype pipeline (single cutoff 2011-01-01, random 80/20 customer split).

A0  original HT: first 20 lines of the FULL ledger (includes post-cutoff lines), scaler fitted on all rows
A1  first 20 lines restricted to pre-cutoff history
A2  last 20 pre-cutoff lines (most recent behaviour)
A3  A2 with the scaler fitted on training rows only
RF / XGBoost exactly as in the prototype scripts. History = pre-cutoff Monetary scaled to the label length.
Trees/History run on the original split (random_state=42) and 10 further random splits; HT variants on the first 5.
"""
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / '.deps'))
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from models import fit_prototype

SRC = ROOT.parent / 'Customer_Lifetime_Value_Prediction'
CUT = pd.Timestamp('2011-01-01')
SPLITS = [42] + list(range(1, 11))
HT_SPLITS = SPLITS[:5]          # HT variants are costlier: original split + 4 more


def sequences():
    df = pd.read_csv(SRC / 'data/processed/clean_data.csv', parse_dates=['InvoiceDate'])
    df = df.sort_values(['Customer ID', 'InvoiceDate'])          # same (unstable) sort as the prototype script
    full = {c: g.Revenue.tolist() for c, g in df.groupby('Customer ID')}
    pre = {c: g.Revenue.tolist() for c, g in df[df.InvoiceDate < CUT].groupby('Customer ID')}
    span_h = (df[df.InvoiceDate < CUT].InvoiceDate.max() - df.InvoiceDate.min()).days
    span_y = (df.InvoiceDate.max() - CUT).days
    return full, pre, span_y / span_h


def pad(seq, first=True):
    s = list(seq[:20] if first else seq[-20:])
    s = s + [0] * (20 - len(s)) if first else [0] * (20 - len(s)) + s
    return s


def scale(X, tr=None):
    flat = X.reshape(-1, 4) if tr is None else X[tr].reshape(-1, 4)
    return ((X.reshape(len(X), 5, 4) - flat.mean(0)) / flat.std(0)).astype(np.float32)


def scores(y, p, leak=None):
    out = dict(MAE=mean_absolute_error(y, p), RMSE=np.sqrt(np.mean((y - p) ** 2)), R2=r2_score(y, p))
    return out


def main():
    clv = pd.read_csv(SRC / 'data/processed/clv_dataset.csv')
    with open(SRC / 'data/sequence/customer_sequences.pkl', 'rb') as f:
        stored = pickle.load(f)
    full, pre, ratio = sequences()
    ids = clv['Customer ID'].values
    assert all(stored[c][:20] == full[c][:20] for c in ids[:200]), 'stored sequences differ from rebuild'
    y = clv.CLV.to_numpy(float)
    leak = np.array([len(full[c][:20]) > len(pre.get(c, [])[:20]) or full[c][:20] != pre.get(c, [])[:20] for c in ids])
    print('customers', len(ids), 'with post-cutoff lines in the original input', leak.sum(), flush=True)
    X = {'A0': np.array([pad(full[c]) for c in ids], float),
         'A1': np.array([pad(pre[c]) for c in ids], float),
         'A2': np.array([pad(pre[c], first=False) for c in ids], float)}
    F = clv[['Recency', 'Frequency', 'Monetary']]
    rows = []
    idx = np.arange(len(y))
    for split in SPLITS:
        tr, te = train_test_split(idx, test_size=0.2, random_state=split)
        mask = np.zeros(len(y), bool)
        mask[tr] = True
        res = {}
        rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(F.iloc[tr], y[tr])
        res['RF'] = rf.predict(F.iloc[te])
        xgb = XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42).fit(F.iloc[tr], y[tr])
        res['XGBoost'] = xgb.predict(F.iloc[te])
        res['History'] = clv.Monetary.values[te] * ratio
        res['Zero'] = np.zeros(len(te))
        if split in HT_SPLITS:
            for name, Xa in X.items():
                Z = scale(Xa)
                res[name] = fit_prototype(42, Z[tr], y[tr], Z[te])
            Z = scale(X['A2'], mask)
            res['A3'] = fit_prototype(42, Z[tr], y[tr], Z[te])
        for name, p in res.items():
            s = scores(y[te], p)
            s.update(split=split, model=name, n_test=len(te), leak_test=int(leak[te].sum()),
                     MAE_leak=mean_absolute_error(y[te][leak[te]], p[leak[te]]) if leak[te].any() else np.nan,
                     top1_share=np.sort(y[te])[-max(1, len(te) // 100):].sum() / y[te].sum())
            rows.append(s)
            print(split, name, {k: round(v, 4) for k, v in s.items() if isinstance(v, float)}, flush=True)
        pd.DataFrame(rows).to_csv(ROOT / 'results' / 'audit.csv', index=False)


if __name__ == '__main__':
    (ROOT / 'results').mkdir(exist_ok=True)
    main()
