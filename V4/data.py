"""Build rolling-origin customer cohorts for Online Retail II (UK) and Complete Journey (CJ).

For each forecast origin t the observation window is [t-L, t) and the outcome window is [t, t+h).
Every row keeps its customer id and origin date, so predictions can be joined by key.
Outputs: cohorts/{site}.csv (one row per customer-origin) and cohorts/{site}.npz (sequence tensors
aligned with the CSV rows).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / '.deps'))
OUT = ROOT / 'cohorts'
UK_CSV = ROOT.parent / 'Customer_Lifetime_Value_Prediction/data/raw/online_retail_II.csv'
CJ_RDS = ROOT.parent / 'V2/transactions.rds'
CJ_CSV = ROOT.parent / 'V2/journey_raw.csv'

N_INV, N_LINE, N_TAIL = 16, 8, 20      # invoices kept, lines per invoice, raw lines for the original HT input
SETTINGS = {'UK': dict(h=90, start='2010-06-09'), 'CJ': dict(h=45, start='2017-04-02')}
ORIGINS = [0, 1, 2, 3, 3.5, 4, 4.5, 5]   # k<2 fit, k=2 validation, k>=3 test (k<3 refit)


def read(site):
    if site == 'UK':
        a = pd.read_csv(UK_CSV, low_memory=False).drop_duplicates()
        a = a.rename(columns={'Customer ID': 'id', 'InvoiceDate': 'ts', 'Invoice': 'bill',
                              'StockCode': 'sku', 'Quantity': 'q'})
        a['v'] = a.Price * a.q
    else:
        if not CJ_CSV.exists():
            import pyreadr
            pyreadr.read_r(str(CJ_RDS))[None].to_csv(CJ_CSV, index=False)
        a = pd.read_csv(CJ_CSV).rename(columns=dict(household_id='id', transaction_timestamp='ts',
                                                    basket_id='bill', product_id='sku',
                                                    quantity='q', sales_value='v'))
    a = a.loc[a.id.notna() & (a.q > 0) & (a.v > 0), ['id', 'ts', 'bill', 'sku', 'q', 'v']].copy()
    a['id'] = a.id.astype(int)
    a['ts'] = pd.to_datetime(a.ts)
    a['day'] = a.ts.dt.normalize()
    a['code'] = (pd.util.hash_pandas_object(a.sku.astype(str), index=False) % 4096 + 1).astype(int)
    return a.sort_values(['id', 'ts', 'bill'], kind='stable').reset_index(drop=True)


def cohort(a, t, h, n_inv=N_INV, n_line=N_LINE):
    L = 2 * h
    hist = a[(a.day >= t - pd.Timedelta(days=L)) & (a.day < t)]
    y = a[(a.day >= t) & (a.day < t + pd.Timedelta(days=h))].groupby('id').v.sum()
    g = hist.groupby('id')
    z = g.agg(last=('day', 'max'), first=('day', 'min'), freq=('day', 'nunique'), total=('v', 'sum'),
              invoices=('bill', 'nunique'))
    z['r'] = (t - z['last']).dt.days
    z['age'] = (t - z['first']).dt.days
    z['y'] = y.reindex(z.index, fill_value=0.0)
    z = z.reset_index()
    n = len(z)
    key = pd.Series(np.arange(n), index=z.id)

    b = hist.groupby(['id', 'bill'], sort=False).agg(day=('ts', 'max'), amount=('v', 'sum'),
                                                       count=('v', 'size')).reset_index()
    b = b.sort_values(['id', 'day'], kind='stable')
    b['age'] = (t - b.day.dt.normalize()).dt.days
    b['gap'] = b.groupby('id').day.diff().dt.days.fillna(0).clip(lower=0)
    b = b.groupby('id').tail(n_inv).copy()
    b['slot'] = b.groupby('id').cumcount()
    # right-align: most recent invoice always in the last slot
    b['slot'] = b.slot + n_inv - b.groupby('id').slot.transform('size')
    b['i'] = b.id.map(key).values

    items = hist.merge(b[['id', 'bill', 'i', 'slot']], on=['id', 'bill'], validate='many_to_one')
    items = items.sort_values('v', ascending=False, kind='stable')
    items['j'] = items.groupby(['i', 'slot']).cumcount()
    items = items[items.j < n_line]

    inv = np.zeros((n, n_inv, 4), np.float32)
    inv[b.i.values, b.slot.values] = np.log1p(b[['amount', 'count', 'age', 'gap']].values) / 4
    prod = np.zeros((n, n_inv, n_line), np.int16)
    num = np.zeros((n, n_inv, n_line, 2), np.float32)
    ix = (items.i.values, items.slot.values, items.j.values)
    prod[ix] = items.code.values
    num[ix] = np.log1p(items[['q', 'v']].values) / 4

    # input of the original prototype HT: line revenues, the last 20 lines before t (0-padded)
    tail = hist.groupby('id').tail(N_TAIL)
    tail = tail.assign(i=tail.id.map(key).values)
    tail['j'] = tail.groupby('id').cumcount()
    tail['j'] = tail.j + N_TAIL - tail.groupby('id').j.transform('size')
    lines = np.zeros((n, N_TAIL), np.float32)
    lines[tail.i.values, tail.j.values] = tail.v.values
    assert (inv[:, -1, 0] > 0).all()
    return z, dict(inv=inv, prod=prod, num=num, lines=lines)


def build(site):
    a = read(site)
    s = SETTINGS[site]
    frames, arrays = [], []
    for k in ORIGINS:
        t = pd.Timestamp(s['start']) + pd.Timedelta(days=int(s['h'] * k))
        assert t - pd.Timedelta(days=2 * s['h']) >= a.day.min() and t + pd.Timedelta(days=s['h']) <= a.day.max() + pd.Timedelta(days=1)
        z, arr = cohort(a, t, s['h'])
        z['date'], z['k'] = str(t.date()), k
        frames.append(z)
        arrays.append(arr)
        print(site, k, t.date(), len(z), round(z.y.mean(), 2), round((z.y == 0).mean(), 3), flush=True)
    d = pd.concat(frames, ignore_index=True)
    d[['id', 'date', 'k', 'r', 'freq', 'total', 'invoices', 'age', 'y']].to_csv(OUT / f'{site}.csv', index=False)
    np.savez_compressed(OUT / f'{site}.npz', **{key: np.concatenate([x[key] for x in arrays]) for key in arrays[0]})


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for site in sys.argv[1:] or ['UK', 'CJ']:
        build(site)
