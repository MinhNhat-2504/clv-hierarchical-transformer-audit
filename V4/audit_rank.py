"""Diagnostics for the original HT on the original split: is the forecast close to a constant?
Writes results/audit_rank.csv with prediction spread and rank agreement for RF, History and A0-A3."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / '.deps'))
import audit
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from models import fit_prototype
import pickle

clv = pd.read_csv(audit.SRC / 'data/processed/clv_dataset.csv')
full, pre, ratio = audit.sequences()
ids = clv['Customer ID'].values
y = clv.CLV.to_numpy(float)
X = {'A0': np.array([audit.pad(full[c]) for c in ids], float),
     'A1': np.array([audit.pad(pre[c]) for c in ids], float),
     'A2': np.array([audit.pad(pre[c], first=False) for c in ids], float)}
idx = np.arange(len(y))
tr, te = train_test_split(idx, test_size=0.2, random_state=42)
mask = np.zeros(len(y), bool)
mask[tr] = True
F = clv[['Recency', 'Frequency', 'Monetary']]
res = {'RF': RandomForestRegressor(n_estimators=100, random_state=42).fit(F.iloc[tr], y[tr]).predict(F.iloc[te]),
       'History': clv.Monetary.values[te] * ratio}
for name, Xa in X.items():
    Z = audit.scale(Xa)
    res[name] = fit_prototype(42, Z[tr], y[tr], Z[te])
Z = audit.scale(X['A2'], mask)
res['A3'] = fit_prototype(42, Z[tr], y[tr], Z[te])
rows = []
for name, p in res.items():
    rows.append(dict(model=name, mean=p.mean(), sd=p.std(), cv=p.std() / p.mean(), p10=np.percentile(p, 10),
                     p90=np.percentile(p, 90), spearman=spearmanr(y[te], p).statistic,
                     MAE=np.mean(np.abs(y[te] - p)), median_y=np.median(y[te]), mean_y=y[te].mean()))
out = pd.DataFrame(rows)
out.to_csv(ROOT / 'results' / 'audit_rank.csv', index=False)
print(out.round(3).to_string())
