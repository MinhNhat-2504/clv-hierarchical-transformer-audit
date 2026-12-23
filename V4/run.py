"""Temporal benchmark. Usage: python run.py UK [models...]
Tuning: Optuna (TPE, 20 trials, training seed 17, sampler seed 23) fits on origins k<2 and scores MAE on k=2.
Final: refit on k<3 with five seeds, predict every test origin k>=3.
Predictions are written to preds/{site}/{model}.csv keyed by id and date."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / '.deps'))
import optuna
from models import DEV, fit_neural, fit_prototype, tree
from data import read, SETTINGS

optuna.logging.set_verbosity(optuna.logging.WARNING)
SEEDS = [17, 42, 91, 123, 2026]
TRIALS = 20
NEURAL = ['RFM-NN', 'HT', 'HT-seq', 'LSTM']
TREES = ['RF', 'LightGBM', 'XGBoost']
ALL = ['History', 'BG/NBD+GG', 'HT-orig'] + TREES + NEURAL


def load(site):
    d = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
    arr = dict(np.load(ROOT / 'cohorts' / f'{site}.npz'))
    return d, arr


def split(d, v):
    """v=2: fit k<2, score k=2. v=3: fit k<3, score k>=3."""
    a = (d.k < v).values
    b = (d.k == 2).values if v == 2 else (d.k >= 3).values
    return a, b


def neural_tensors(d, arr, a, b):
    R = np.log1p(d[['r', 'freq', 'total']].to_numpy(float))
    R = (R - R[a].mean(0)) / R[a].std(0)
    full = [R, arr['inv'], arr['prod'].astype(np.int64), arr['num']]
    to = lambda x, m: torch.tensor(x[m], device=DEV, dtype=torch.long if x.dtype == np.int64 else torch.float32)
    return [to(x, a) for x in full], [to(x, b) for x in full]


def space(model, t, expanded=False):
    if model in NEURAL:
        widths = [16, 32, 64, 128] if expanded else [16, 32, 64]
        epochs = [10, 20, 30, 60] if expanded else [10, 20, 30]
        p = dict(width=t.suggest_categorical('width', widths),
                 lr=t.suggest_float('lr', 1e-3, 1e-2, log=True),
                 epochs=t.suggest_categorical('epochs', epochs),
                 wd=t.suggest_categorical('wd', [1e-4, 1e-2]),
                 dropout=t.suggest_categorical('dropout', [0.0, 0.1, 0.2]))
        if model != 'RFM-NN':
            p['layers'] = t.suggest_categorical('layers', [1, 2])
        if model.startswith('HT'):
            p['heads'] = t.suggest_categorical('heads', [2, 4])
        return p
    if model == 'RF':
        return dict(n=t.suggest_categorical('n', [200, 400]), depth=t.suggest_int('depth', 3, 14),
                    leaf=t.suggest_int('leaf', 1, 60, log=True),
                    features=t.suggest_categorical('features', [1.0, 0.67]))
    p = dict(n=t.suggest_categorical('n', [100, 200, 400]), lr=t.suggest_float('lr', 0.01, 0.2, log=True),
             leaf=t.suggest_int('leaf', 1, 60, log=True))
    if model == 'LightGBM':
        p['leaves'] = t.suggest_int('leaves', 4, 64, log=True)
    else:
        p['depth'] = t.suggest_int('depth', 2, 8)
    return p


def predict(model, d, arr, v, seed, params):
    a, b = split(d, v)
    y = d.y.to_numpy(float)
    if model in NEURAL:
        tr, te = neural_tensors(d, arr, a, b)
        return fit_neural(model, seed, tr, te, y[a], **params)
    X = d[['r', 'freq', 'total']].to_numpy(float)
    reg = tree(model, seed, params).fit(X[a], y[a])
    return np.maximum(0, reg.predict(X[b]))


def tuned(site, model, d, arr, out, expanded=False):
    cfg = out / f'{model}.json'
    if cfg.exists():
        return json.loads(cfg.read_text())
    yv = d.y[d.k == 2].to_numpy(float)

    def objective(t):
        p = space(model, t, expanded)
        mae = np.mean(np.abs(predict(model, d, arr, 2, 17, p) - yv))
        print(site, model, t.number, round(mae, 3), p, flush=True)
        return mae
    # persistent study: a crashed process resumes from the completed trials
    study = optuna.create_study(study_name=model, storage=f'sqlite:///{(out / "optuna.db").as_posix()}',
                                load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=23, n_startup_trials=6))
    if expanded and not study.trials:
        # Test the joint upper boundary within the same 20-trial budget.
        study.enqueue_trial({'width': 128, 'epochs': 60})
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    if done < TRIALS:
        study.optimize(objective, n_trials=TRIALS - done)
    study.trials_dataframe().query("state == 'COMPLETE'").to_csv(out / f'{model}_trials.csv', index=False)
    best = study.best_trial
    params = space(model, optuna.trial.FixedTrial(best.params), expanded)
    cfg.write_text(json.dumps(dict(params=params, val_mae=best.value)))
    return dict(params=params, val_mae=best.value)


def bgnbd(site, d):
    """BG/NBD + Gamma-Gamma fitted on each origin's observation window (repeat purchase days)."""
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    from scipy.special import hyp2f1
    from scipy.stats import nbinom
    a = read(site)
    h = SETTINGS[site]['h']
    preds = []
    for date, z in d[d.k >= 3].groupby('date', sort=False):
        t = pd.Timestamp(date)
        hist = a[(a.day >= t - pd.Timedelta(days=2 * h)) & (a.day < t)]
        daily = hist.groupby(['id', 'day']).v.sum().reset_index()
        g = daily.groupby('id')
        z = z.set_index('id')
        x = (z.freq - 1).astype(float)
        age = z.age.astype(float)
        rec = age - z.r
        first = g.v.first().reindex(z.index)
        val = (z.total - first) / x.clip(lower=1)
        bg = BetaGeoFitter(0.001).fit(x, rec, age, tol=1e-10,
                                      bounds=[(None, None)] * 2 + [(np.log(0.001), None)] * 2)
        gg = GammaGammaFitter(0).fit(x[x > 0], val[x > 0], q_constraint=True, tol=1e-5)
        r_, alpha, A, B = bg.params_
        c = A + B + x - 1
        f = hyp2f1(r_ + x, B + x, c, h / (alpha + age + h))
        count = c / (A - 1) * (1 - f * ((alpha + age) / (alpha + age + h)) ** (r_ + x)) \
            * bg.conditional_probability_alive(x, rec, age)
        with np.errstate(invalid='ignore', divide='ignore'):
            ref = bg.predict(h, x, rec, age)
        good = np.isfinite(ref)
        np.testing.assert_allclose(count[good], ref[good], rtol=1e-6, atol=1e-7)
        if (~good).any():   # Lifetimes returns NaN when the hypergeometric term is negative (x=0)
            assert (x[~good] == 0).all()
            prob = (alpha + age[~good].values) / (alpha + age[~good].values + h)
            j = np.arange(400)
            alt = nbinom.sf(j, r_, prob[:, None]) @ np.r_[1.0, np.cumprod((B + j[:-1]) / (A + B + j[:-1]))]
            np.testing.assert_allclose(count[~good], alt, rtol=1e-6, atol=1e-7)
        p = count * gg.conditional_expected_average_profit(x, val)
        assert np.isfinite(p).all() and p.min() >= 0
        print(site, date, len(z), 'nonfinite lifetimes:', int((~good).sum()), flush=True)
        preds.append(pd.DataFrame({'id': z.index, 'date': date, 'mean': p.values}))
    return pd.concat(preds)


def prototype(d, arr, seed):
    a, b = split(d, 3)
    X = arr['lines'].astype(np.float64)
    flat = X[a].reshape(-1, 4)
    mu, sd = flat.mean(0), flat.std(0)             # scaler fitted on the training rows only
    Z = ((X.reshape(len(X), 5, 4) - mu) / sd).astype(np.float32)
    return fit_prototype(seed, Z[a], d.y[a].to_numpy(float), Z[b])


def main(site, models, expanded=False):
    if expanded and (models != ['HT'] or site not in ('UK', 'CJ')):
        raise ValueError('Expected run.py UK|CJ HT --expanded')
    out = ROOT / 'preds' / ('expanded' if expanded else '') / site
    out.mkdir(parents=True, exist_ok=True)
    d, arr = load(site)
    test = d[d.k >= 3][['id', 'date']].reset_index(drop=True)
    for model in models:
        dest = out / f'{model.replace("/", "_")}.csv'
        if dest.exists():
            print('skip', dest)
            continue
        start = time.perf_counter()
        if model == 'History':
            res = test.assign(mean=(d.total[d.k >= 3] / 2).to_numpy())     # h/L = 1/2
        elif model == 'BG/NBD+GG':
            res = test.merge(bgnbd(site, d), on=['id', 'date'], how='left', validate='one_to_one')
        else:
            cfg = None if model == 'HT-orig' else tuned(site, model, d, arr, out, expanded)
            parts = out / '_parts'
            parts.mkdir(exist_ok=True)
            cols = {}
            for s in SEEDS:
                part = parts / f'{model.replace("/", "_")}_{s}.npy'
                if not part.exists():
                    p = prototype(d, arr, s) if model == 'HT-orig' else predict(model, d, arr, 3, s, cfg['params'])
                    np.save(part, p)
                cols[str(s)] = np.load(part)
                print(site, model, 'seed', s, round(np.mean(np.abs(cols[str(s)] - d.y[d.k >= 3].values)), 3), flush=True)
            res = test.assign(**cols)
            res['mean'] = res[[str(s) for s in SEEDS]].mean(1)
        assert res['mean'].notna().all() and len(res) == len(test)
        res.to_csv(dest, index=False)
        print('done', site, model, round(time.perf_counter() - start, 1), 's', flush=True)


if __name__ == '__main__':
    import os
    if os.environ.get('CLV_RUN') != '1' and 'PYTORCH_CUDA_ALLOC_CONF' not in os.environ:   # only via retry.sh
        sys.exit('set CLV_RUN=1 (use retry.sh)')
    site = sys.argv[1]
    expanded = '--expanded' in sys.argv[2:]
    main(site, [m for m in sys.argv[2:] if m != '--expanded'] or ALL, expanded)
