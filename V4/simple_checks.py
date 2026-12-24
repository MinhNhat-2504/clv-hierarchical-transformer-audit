"""Stronger simple benchmarks, added after the main results were known (CPU, no neural networks).

  py -3.11 -B simple_checks.py train UK CJ     forecasts of LightGBM with two losses for data with many zeros
  py -3.11 -B simple_checks.py score           results/simple_checks.json

1. Scaled History multiplies the spending-rate rule by one constant, chosen in steps of 0.01 for the lowest MAE over
   the development origins (k < 3).
2. LightGBM-2S multiplies a purchase classifier by a gamma regression of positive revenue. LightGBM-TW is one model
   with a Tweedie loss, whose variance power is tuned too. Inputs, search space, number of trials and refit seeds are
   those of LightGBM and, with the 12 summaries (+), of LightGBM+.
3. Same season takes the outcome sales of the cohort formed 364 days earlier as the forecast of total sales. It needs
   two years of data, so it covers UK only.

Neither command overwrites a file. Every difference is a minus b with a 95% percentile interval, in the format of
extra_checks.py: customers are resampled with all their origins, and seeds='independent' also resamples the training
seeds of the two models separately.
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

import data                                            # also puts the local package folder on the path
import extra_checks as ec

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'preds' / 'losses'
KINDS = ('LightGBM-2S', 'LightGBM-TW')
RFM = ['r', 'freq', 'total']
FEATURES = ['r', 'freq', 'total', 'tenure', 'freq_all', 'total_all', 'age', 'gap_cv', 'inv_value', 'lines_per_inv',
            'n_products', 'trend']                     # same order as in robustness.py
TRIALS, SEARCH_SEED = 20, 17
LAG = 364                                              # 52 weeks, so the weekdays match
PAIRS = ([('Scaled History', 'History')]
         + [(m, 'Scaled History') for m in ('RFM-NN', 'LSTM', 'HT', 'RFM-NN+', 'HT+')]
         + [(m, 'LightGBM') for m in KINDS] + [(m + '+', 'LightGBM+') for m in KINDS]
         + [(a, b) for a in ('HT', 'RFM-NN') for b in KINDS]
         + [(a, b + '+') for a in ('HT+', 'RFM-NN+') for b in KINDS])


# ---------------------------------------------------------------- tree ensembles
def fit(kind, p, seed, x, y, z):
    from lightgbm import LGBMClassifier, LGBMRegressor
    s = dict(n_estimators=p['n'], learning_rate=p['lr'], num_leaves=p['leaves'], min_child_samples=p['leaf'],
             subsample=0.85, subsample_freq=1, random_state=seed, verbosity=-1, n_jobs=4)
    if kind == 'LightGBM-TW':
        return LGBMRegressor(objective='tweedie', tweedie_variance_power=p['power'], **s).fit(x, y).predict(z)
    bought = y > 0
    chance = LGBMClassifier(**s).fit(x, bought).predict_proba(z)[:, 1]
    return chance * LGBMRegressor(objective='gamma', **s).fit(x[bought], y[bought]).predict(z)


def space(kind, t):
    p = dict(n=t.suggest_categorical('n', [100, 200, 400]), lr=t.suggest_float('lr', 0.01, 0.2, log=True),
             leaf=t.suggest_int('leaf', 1, 60, log=True), leaves=t.suggest_int('leaves', 4, 64, log=True))
    if kind == 'LightGBM-TW':
        p['power'] = t.suggest_categorical('power', [1.1, 1.3, 1.5, 1.7, 1.9])
    return p


def save(frame, path):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix('.tmp')
    frame.to_csv(tmp, index=False)
    tmp.rename(path)


def train(site):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    out = OUT / site
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
    f = pd.read_csv(ROOT / 'preds' / 'rfmplus' / site / 'features.csv', float_precision='round_trip')
    assert f[ec.KEYS].equals(d[ec.KEYS])
    y, k = d.y.to_numpy(float), d.k.to_numpy()
    for plus, x in {'': d[RFM].to_numpy(float), '+': f[FEATURES].to_numpy(float)}.items():
        for kind in KINDS:
            dest = out / f'{kind}{plus}.csv'
            if dest.exists():
                continue
            start = time.perf_counter()
            study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=23, n_startup_trials=6))
            study.optimize(lambda t: np.abs(fit(kind, space(kind, t), SEARCH_SEED, x[k < 2], y[k < 2], x[k == 2])
                                            - y[k == 2]).mean(), n_trials=TRIALS)
            p = space(kind, optuna.trial.FixedTrial(study.best_params))
            pred = d.loc[k >= 3, ec.KEYS].reset_index(drop=True)
            for seed in ec.SEEDS:
                pred[seed] = fit(kind, p, int(seed), x[k < 3], y[k < 3], x[k >= 3])
            pred['mean'] = pred[ec.SEEDS].mean(axis=1)
            assert np.isfinite(pred['mean']).all() and (pred['mean'] >= 0).all()
            trials = study.trials_dataframe()
            save(trials.assign(selected=trials.number == study.best_trial.number), out / f'{kind}{plus}_trials.csv')
            save(pred, dest)
            print(site, kind + plus, 'validation MAE', round(study.best_value, 2), p,
                  round(time.perf_counter() - start), 'seconds', flush=True)


# ---------------------------------------------------------------- scores
def history_constant(raw):
    """Constant with the lowest MAE over the development origins, in steps of 0.01."""
    dev = raw[raw.k < 3]
    rule, y = dev.total.to_numpy() / 2, dev.y.to_numpy()
    grid = np.round(np.arange(0.01, 2.005, 0.01), 2)
    return float(grid[np.argmin([np.abs(c * rule - y).mean() for c in grid])])


@lru_cache(None)
def load(site):
    """Outcomes and forecasts of extra_checks.py plus the new ones."""
    D = ec.load(site)
    mean, single = dict(D.mean), dict(D.single)
    c = history_constant(D.raw)
    np.testing.assert_allclose(mean['History'][:, 0], D.raw[D.raw.k >= 3].total / 2, rtol=1e-6)
    mean['Scaled History'] = single['Scaled History'] = c * mean['History']
    keys = D.raw.loc[D.raw.k >= 3, ec.KEYS].reset_index(drop=True)
    for m in [kind + plus for plus in ('', '+') for kind in KINDS]:
        p = pd.read_csv(OUT / site / f'{m}.csv')
        assert p[ec.KEYS].equals(keys)
        mean[m], single[m] = p[['mean']].to_numpy(float), p[ec.SEEDS].to_numpy(float)
    return D, mean, single, c


def difference(site, a, b, seeds):
    D, mean, single, _ = load(site)
    q = mean if seeds == 'fixed' else single
    raw, equal = ec.point(D.y, mean[a], mean[b])
    out = dict(a=a, b=b, seeds=seeds, dmae=raw, dmae_equal=equal, **ec.two_way(D.y, D.ids, q[a], q[b], seeds=seeds))
    if seeds == 'fixed':
        out.update(zip(('dgini', 'g_low', 'g_high'), ec.gini_diff(D.y, D.ids, D.dates, mean[a], mean[b])))
    return out


def scores(site):
    D, mean, single, c = load(site)
    out = {}
    for m in ['Scaled History'] + [kind + plus for plus in ('', '+') for kind in KINDS]:
        out[m] = ec.model_scores(D.y, mean[m][:, 0], D.ix, D.one_invoice)
        if single[m].shape[1] > 1:
            t = pd.read_csv(OUT / site / f'{m}_trials.csv')
            assert len(t) == TRIALS and t.selected.sum() == 1 and t.value[t.selected].item() == t.value.min()
            out[m].update(seed_sd=np.std(np.abs(single[m] - D.y[:, None]).mean(0), ddof=1),
                          validation_mae=t.value.min(),
                          settings={col[7:]: t.loc[t.selected, col].item() for col in t if col.startswith('params_')})
    return dict(constant=c, models=out)


def same_season():
    """Ratio of the same-season forecast to realized sales, and its error for other lags and window lengths."""
    raw = pd.read_csv(ROOT / 'cohorts' / 'UK.csv')
    a = data.read('UK').groupby(['id', 'day'], as_index=False).v.sum()
    first, h = a.day.min(), pd.Timedelta(days=data.SETTINGS['UK']['h'])

    def total(t, window):
        ids = a.id[(a.day >= t - window) & (a.day < t)].unique()
        later = a[(a.day >= t) & (a.day < t + h)]
        return later.v[later.id.isin(ids)].sum()

    origins = {k: pd.Timestamp(g.date.iloc[0]) for k, g in raw[raw.k >= 3].groupby('k')}
    actual = {k: raw.y[raw.k == k].sum() for k in origins}
    for k, t in origins.items():
        np.testing.assert_allclose(total(t, 2 * h), actual[k])     # the same code gives the realized totals

    def ratios(lag, window):
        return [total(t - pd.Timedelta(days=lag), window) / actual[k] for k, t in origins.items()]

    def error(r):
        return 100 * np.mean(np.abs(np.array(r) - 1))

    main = ratios(LAG, 2 * h)
    return dict(ratio_by_origin=main, period_error=error(main),
                window_days=[min(2 * h, t - pd.Timedelta(days=LAG) - first).days for t in origins.values()],
                other_choices=[dict(lag=lag, window_days=days, period_error=error(ratios(lag, pd.Timedelta(days=days))))
                               for days in (180, 90) for lag in range(357, 372, 7)])


def score():
    path = ROOT / 'results' / 'simple_checks.json'
    if path.exists():
        raise FileExistsError(path)
    start = time.perf_counter()
    result = {'UK': {}, 'CJ': {}}
    result['UK']['same_season'] = same_season()                    # before the workers start, to limit memory use
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 4))) as pool:
        jobs = {site: [pool.submit(difference, site, a, b, s) for a, b in PAIRS for s in ('fixed', 'independent')]
                for site in result}
        for site, waiting in jobs.items():
            result[site].update(scores(site), contrasts=[j.result() for j in waiting])
    with path.open('x', encoding='utf-8') as fp:
        json.dump(result, fp, indent=1, default=float, allow_nan=False)
    print('Created', path, 'in', round(time.perf_counter() - start), 'seconds')


if __name__ == '__main__':
    if sys.argv[1:] == ['score']:
        score()
    elif sys.argv[1:2] == ['train']:
        for name in sys.argv[2:] or ('UK', 'CJ'):
            train(name)
    else:
        sys.exit(__doc__)
