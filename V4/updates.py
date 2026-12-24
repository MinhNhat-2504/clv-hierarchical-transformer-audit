"""Update the learned models at every test date, as a retailer could. An exploratory check.

  py -3.11 -B updates.py check                                              one fit per network must repeat the stored one
  ./retry.sh logs/updates.log py -3.11 -B -W ignore updates.py train UK CJ
  py -3.11 -B updates.py score                                              results/updates.json

The primary evaluation freezes all learned models after the development origins, while BG/NBD+GG is estimated again at
each test origin. Here each learned model is trained again at origins 4, 4.5 and 5 on all earlier origins whose outcome window
has closed by then. At origins 3 and 3.5 no further window has closed, so the stored forecasts stay. Inputs, selected
settings and the five seeds do not change. Each fit has its own checkpoint in preds/updates/{site}/_parts/.

score reports every model over the five test origins (all) and over the three origins with new fits (last_three). Every
difference is a minus b with a 95% percentile interval, as in extra_checks.py. seeds='independent' also resamples the
training seeds of the two models separately. long_histories compares models on customers with six or more invoices in the
observation window, over all five origins, with frozen and with updated forecasts.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

if __name__ == '__main__' and 'score' in sys.argv:     # the worker processes inherit this
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np
import pandas as pd

import extra_checks as ec
import simple_checks as sc

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'preds' / 'updates'
NETWORKS = ('RFM-NN', 'LSTM', 'HT')
TREES = ('RF', 'LightGBM', 'XGBoost') + sc.KINDS
MODELS = [m + plus for m in NETWORKS + TREES for plus in ('', '+') if m + plus != 'LSTM+']
TRAIN = {t: [j for j in (0, 1, 2) + ec.TEST if j + 1 <= t] for t in ec.LATE}      # origin j closes at j + 1
RULES = ['History', 'Scaled History']                  # nothing to train
PAIRS = ([(a, b, o) for a, b in (('HT+', 'RFM-NN+'), ('HT', 'RFM-NN'), ('HT', 'LSTM'), ('HT', 'History'), ('RFM-NN', 'History'),
                                 ('HT+', 'History'), ('RFM-NN+', 'History'), ('HT+', 'Scaled History'),
                                 ('RFM-NN+', 'Scaled History'), ('RFM-NN+', 'RFM-NN'), ('HT+', 'HT'))
          for o in ('all', 'last_three')])
LONG = [('HT+', 'RFM-NN+'), ('HT', 'RFM-NN'), ('HT+', 'History'), ('RFM-NN+', 'History')]


def stored_file(site, m):
    if m.rstrip('+') in sc.KINDS:
        return sc.OUT / site / f'{m}.csv'
    return ROOT / 'preds' / ('rfmplus' if m.endswith('+') else '') / site / f'{m}.csv'


def settings(site, m):
    if m.rstrip('+') in sc.KINDS:
        t = pd.read_csv(sc.OUT / site / f'{m}_trials.csv').query('selected')
        return {c[7:]: t[c].item() for c in t if c.startswith('params_')}
    chosen = json.loads((ROOT / 'results' / 'selected_settings.json').read_text(encoding='utf-8'))[site][m]
    return {key: v for key, v in chosen.items() if key != 'validation_mae'}


# ---------------------------------------------------------------- training
@lru_cache(1)
def inputs(site):
    d = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
    f = pd.read_csv(ROOT / 'preds' / 'rfmplus' / site / 'features.csv', float_precision='round_trip')
    assert f[ec.KEYS].equals(d[ec.KEYS])
    with np.load(ROOT / 'cohorts' / f'{site}.npz') as z:
        sequence = [z['inv'], z['prod'], z['num']]
    return d, {'': d[sc.RFM].to_numpy(float), '+': f[sc.FEATURES].to_numpy(float)}, sequence


def forecast(site, m, seed, train, test):
    """Fit model m on the rows in train and forecast the rows in test."""
    d, features, sequence = inputs(site)
    y, x, p = d.y.to_numpy(float), features['+' if m.endswith('+') else ''], settings(site, m)
    base = m.rstrip('+')
    if base in sc.KINDS:
        return sc.fit(base, p, seed, x[train], y[train], x[test])
    import run
    if base in run.TREES:
        return np.maximum(0, run.tree(base, seed, p).fit(x[train], y[train]).predict(x[test]))
    x = np.sign(x) * np.log1p(np.abs(x))
    sd = x[train].std(0)
    parts = [(x - x[train].mean(0)) / np.where(sd > 0, sd, 1)] + sequence

    def tensors(rows):
        return [run.torch.as_tensor(v[rows], device=run.DEV, dtype=run.torch.long if i == 2 else run.torch.float32)
                for i, v in enumerate(parts)]

    return run.fit_neural(base, seed, tensors(train), tensors(test), y[train], rfm_dim=x.shape[1], **p)


def check():
    for site in ('UK', 'CJ'):
        k = inputs(site)[0].k.to_numpy()
        for m in MODELS:
            if m.rstrip('+') in NETWORKS:
                old = pd.read_csv(stored_file(site, m))['17'].to_numpy()
                gap = np.abs(forecast(site, m, 17, k < 3, k >= 3) - old)
                print(site, m, 'mean absolute change of the forecasts', round(gap.mean(), 4), flush=True)
                assert gap.mean() < .01 * old.mean()


def train(site, models):
    parts = OUT / site / '_parts'
    parts.mkdir(parents=True, exist_ok=True)
    k = inputs(site)[0].k.to_numpy()
    for m in models:
        for t, origins in TRAIN.items():
            for seed in ec.SEEDS:
                path = parts / f'{m}_{t}_{seed}.npy'
                if path.exists():
                    continue
                start = time.perf_counter()
                p = forecast(site, m, int(seed), np.isin(k, origins), k == t)
                assert np.isfinite(p).all() and (p >= 0).all()
                tmp = path.with_suffix('.tmp.npy')
                np.save(tmp, p)
                tmp.rename(path)
                print(site, m, t, seed, round(time.perf_counter() - start, 1), 'seconds', flush=True)


# ---------------------------------------------------------------- scores
@lru_cache(None)
def load(site):
    """Frozen and updated forecasts, (rows, seeds). They differ only at the last three origins."""
    D, mean, single, _ = sc.load(site)
    frozen = {m: single[m] for m in RULES + MODELS}
    new = {m: single[m] for m in RULES}
    for m in MODELS:
        np.testing.assert_allclose(frozen[m].mean(1), mean[m][:, 0], rtol=1e-5, atol=1e-3)
        new[m] = frozen[m].copy()
        for t in ec.LATE:
            new[m][D.ix[t]] = np.stack([np.load(OUT / site / '_parts' / f'{m}_{t}_{s}.npy') for s in ec.SEEDS], 1)
    return D, frozen, new


def scores(site):
    D, _, new = load(site)
    out = {}
    for m in MODELS:
        out[m] = ec.model_scores(D.y, new[m].mean(1), D.ix, D.one_invoice)
        late = np.isin(D.k, ec.LATE)
        out[m]['seed_sd'] = np.std(np.abs(new[m] - D.y[:, None]).mean(0), ddof=1)
        out[m]['late_seed_sd'] = np.std(np.abs(new[m] - D.y[:, None])[late].mean(0), ddof=1)
    return out


def difference(site, a, b, origins, seeds):
    """b=None compares the updated model a with its frozen version."""
    D, frozen, new = load(site)
    pa, pb = new[a], frozen[a] if b is None else new[b]
    m = np.isin(D.k, ec.ORIGINS[origins])
    raw, equal = ec.point(D.y[m], pa[m], pb[m])
    if seeds == 'fixed':
        pa, pb = pa.mean(1, keepdims=True), pb.mean(1, keepdims=True)
    out = dict(a=f'{a} updated' if a in MODELS else a, b=f'{a} frozen' if b is None else f'{b} updated' if b in MODELS else b,
               origins=origins, seeds=seeds, dmae=raw, dmae_equal=equal, **ec.two_way(D.y[m], D.ids[m], pa[m], pb[m], seeds=seeds))
    if seeds == 'fixed' and origins == 'all':
        out.update(zip(('dgini', 'g_low', 'g_high'), ec.gini_diff(D.y, D.ids, D.dates, pa, pb)))
    return out


def long_histories(site, a, b, version, seeds):
    """MAE difference for customers with six or more invoices in the observation window."""
    D, frozen, new = load(site)
    m = (D.raw[D.raw.k >= 3].invoices >= 6).to_numpy()
    y, ids, (pa, pb) = D.y[m], D.ids[m], [(frozen if version == 'frozen' else new)[x][m] for x in (a, b)]
    raw, equal = ec.point(y, pa, pb)
    mae = {f'mae_{side}': np.abs(p.mean(1) - y).mean() for side, p in (('a', pa), ('b', pb))}
    if seeds == 'fixed':
        pa, pb = pa.mean(1, keepdims=True), pb.mean(1, keepdims=True)
    return dict(a=a, b=b, version=version, seeds=seeds, forecasts=int(m.sum()), **mae, dmae=raw, dmae_equal=equal,
                **ec.two_way(y, ids, pa, pb, seeds=seeds))


def score():
    path = ROOT / 'results' / 'updates.json'
    if path.exists():
        raise FileExistsError(path)
    start = time.perf_counter()
    todo = [(m, None, 'last_three') for m in MODELS] + PAIRS
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 4))) as pool:
        jobs = {site: [pool.submit(difference, site, *args, s) for args in todo for s in ('fixed', 'independent')]
                for site in ('UK', 'CJ')}
        groups = {site: [pool.submit(long_histories, site, a, b, v, s) for a, b in LONG for v in ('frozen', 'updated')
                         for s in ('fixed', 'independent')] for site in ('UK', 'CJ')}
        result = {site: dict(models=scores(site), contrasts=[j.result() for j in jobs[site]],
                             long_histories=[j.result() for j in groups[site]]) for site in jobs}
    with path.open('x', encoding='utf-8') as fp:
        json.dump(result, fp, indent=1, default=float, allow_nan=False)
    print('Created', path, 'in', round(time.perf_counter() - start), 'seconds')


if __name__ == '__main__':
    if sys.argv[1:] in (['check'], ['score']):
        globals()[sys.argv[1]]()
    elif sys.argv[1:2] == ['train']:
        for name in [a for a in sys.argv[2:] if a in ('UK', 'CJ')] or ('UK', 'CJ'):
            train(name, [a for a in sys.argv[2:] if a in MODELS] or MODELS)
    else:
        sys.exit(__doc__)
