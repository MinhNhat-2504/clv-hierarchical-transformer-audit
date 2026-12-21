"""Score the temporal benchmark. Writes results/{metrics,seeds,tests,groups}.csv."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
MODELS = ['History', 'BG/NBD+GG', 'RF', 'LightGBM', 'XGBoost', 'RFM-NN', 'LSTM', 'HT-orig', 'HT-seq', 'HT']
SEEDS = ['17', '42', '91', '123', '2026']
B = 5000
rng = np.random.default_rng(2026)


def gini(y, p):
    def g(a):
        o = np.argsort(-p if a is None else -a, kind='stable')
        c = np.cumsum(y[o]) / y.sum()
        return (c - np.arange(1, len(y) + 1) / len(y)).sum() / len(y)
    return g(None) / g(y)


def lift_prec(y, p):
    k = int(np.ceil(len(y) / 10))
    top = np.argsort(-p, kind='stable')[:k]
    real = np.argsort(-y, kind='stable')[:k]
    return y[top].mean() / y.mean(), len(np.intersect1d(top, real)) / k


def per_date(d, col):
    rows = []
    for _, g in d.groupby('date'):
        y, p = g.y.to_numpy(), g[col].to_numpy()
        rows.append([gini(y, p), spearmanr(y, p).statistic, *lift_prec(y, p)])
    return np.mean(rows, 0)


def load(site):
    d = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
    d = d[d.k >= 3][['id', 'date', 'k', 'y', 'invoices', 'total']].reset_index(drop=True)
    preds = {}
    for m in MODELS:
        f = ROOT / 'preds' / site / f'{m.replace("/", "_")}.csv'
        if f.exists():
            p = pd.read_csv(f)
            assert (p.id.values == d.id.values).all() and (p.date.values == d.date.values).all()
            preds[m] = p
            d[m] = p['mean'].values
    return d, preds


def metrics(site, d, preds):
    y = d.y.to_numpy()
    rows = []
    for m in preds:
        p = d[m].to_numpy()
        g, rho, lift, prec = per_date(d, m)
        rows.append(dict(site=site, model=m, MAE=np.mean(abs(y - p)), RMSE=np.sqrt(np.mean((y - p) ** 2)),
                         R2=1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2), Gini=g, Spearman=rho,
                         Lift=lift, Precision=prec, Ratio=p.sum() / y.sum(),
                         MAE_nonoverlap=np.mean(abs(y - p)[d.k.isin([3, 4, 5])])))
    rows.append(dict(site=site, model='Zero', MAE=y.mean(), RMSE=np.sqrt(np.mean(y ** 2)), Ratio=0.0))
    seeds = []
    for m, p in preds.items():
        if SEEDS[0] in p:
            for s in SEEDS:
                q = p[s].to_numpy()
                seeds.append(dict(site=site, model=m, seed=s, MAE=np.mean(abs(y - q)),
                                  Gini=np.mean([gini(g.y.to_numpy(), q[g.index]) for _, g in d.groupby('date')])))
    return rows, seeds


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def tests(site, d, target='HT', references=None):
    """Paired HT-minus-reference differences, customer-cluster bootstrap and sign-flip permutation."""
    codes, inv = np.unique(d.id.to_numpy(), return_inverse=True)
    n = len(codes)
    y = d.y.to_numpy()
    counts = np.bincount(inv, minlength=n).astype(float)
    W = rng.multinomial(n, np.ones(n) / n, size=B).astype(float)        # bootstrap weights per customer
    S = rng.choice([-1.0, 1.0], size=(B, n))
    dates = [np.where(d.date.to_numpy() == t)[0] for t in sorted(d.date.unique())]
    rows = []
    if references is None:
        references = [m for m in MODELS if m in d and m != target]
    for ref in references:
        e = np.abs(y - d[target].to_numpy()) - np.abs(y - d[ref].to_numpy())
        s = np.bincount(inv, weights=e, minlength=n)
        delta = s.sum() / len(y)
        boot = (W @ s) / (W @ counts)
        perm = np.abs(S @ s) / len(y)
        p = (1 + np.sum(perm >= abs(delta))) / (B + 1)
        # Gini difference with a smaller customer bootstrap (per-date Gini averaged across dates)
        gd = []
        for b in range(1000):
            w = rng.multinomial(n, np.ones(n) / n)[inv]
            vals = []
            for ix in dates:
                rep = np.repeat(ix, w[ix])
                vals.append(gini(y[rep], d[target].to_numpy()[rep]) - gini(y[rep], d[ref].to_numpy()[rep]))
            gd.append(np.mean(vals))
        g0 = np.mean([gini(y[ix], d[target].to_numpy()[ix]) - gini(y[ix], d[ref].to_numpy()[ix]) for ix in dates])
        rows.append(dict(site=site, target=target, reference=ref, dMAE=delta, low=np.percentile(boot, 2.5),
                         high=np.percentile(boot, 97.5), p=p, dGini=g0, glow=np.percentile(gd, 2.5),
                         ghigh=np.percentile(gd, 97.5)))
    t = pd.DataFrame(rows)
    t['p_holm'] = holm(t.p.values)
    return t


def groups(site, d, preds):
    d = d.assign(group=pd.cut(d.invoices, [0, 1, 5, np.inf], labels=['1', '2-5', '6+']))
    rows = []
    for gname, g in d.groupby('group', observed=True):
        r = dict(site=site, group=gname, share=len(g) / len(d), zero=(g.y == 0).mean(), mean_y=g.y.mean())
        for m in preds:
            r[m] = np.mean(abs(g.y - g[m]))
        rows.append(r)
    return rows


def main(sites):
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    M, S, T, G = [], [], [], []
    for site in sites:
        d, preds = load(site)
        m, s = metrics(site, d, preds)
        M += m
        S += s
        G += groups(site, d, preds)
        if 'HT' in d:
            T.append(tests(site, d))
        print(pd.DataFrame(m).round(3).to_string(), flush=True)
    pd.DataFrame(M).to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(S).to_csv(out / 'seeds.csv', index=False)
    pd.DataFrame(G).to_csv(out / 'groups.csv', index=False)
    if T:
        t = pd.concat(T)
        t.to_csv(out / 'tests.csv', index=False)
        print(t.round(4).to_string())


if __name__ == '__main__':
    main(sys.argv[1:] or ['UK', 'CJ'])
