"""Two post hoc controls for HT+. Uses only the original frozen cohorts and features."""
import argparse
import json
import time

import numpy as np
import pandas as pd

import evaluate as ev
from models import SeqNet
from robustness import ROOT, FEATURES, KEYS, SITES, optuna, predict, run, save_frame, torch

NAMES = ('HT-pool', 'HT-pool-tuned')
FIELDS = ('width', 'lr', 'epochs', 'wd', 'dropout', 'layers')
OUT = ROOT / 'preds' / 'noattn'


def fixed_config(site):
    trials = pd.read_csv(ROOT / 'preds/rfmplus' / site / 'HT+_trials.csv', float_precision='round_trip')
    best, = trials.index[trials.selected]
    assert len(trials) == run.TRIALS and trials.loc[best, 'value'] == trials.value.min()
    return {k: trials.loc[best, 'params_' + k].item() for k in (*FIELDS, 'heads')}


def check_block():
    """CPU invariants for both fit and prediction. Avoid the Transformer eval fast path."""
    for site in SITES:
        cfg = fixed_config(site)
        args = {k:cfg[k] for k in ('width', 'layers', 'dropout', 'heads')}
        def init(name):
            torch.manual_seed(17)
            return SeqNet(name, 0., **args, rfm_dim=len(FEATURES))
        ht, pool = init('HT'), init('HT-pool')
        count = lambda net: sum(p.numel() for p in net.parameters() if p.requires_grad)
        assert count(ht) == count(pool)
        assert not any(isinstance(m, torch.nn.MultiheadAttention) for m in pool.modules())
        for name, param in pool.named_parameters():
            if not name.startswith(('local.', 'glob.')):
                assert torch.equal(param, ht.get_parameter(name))
        for old, new in [(ht.local, pool.local), (ht.glob, pool.glob)]:
            for l, r in zip(old.layers, new, strict=True):
                assert torch.equal(l.self_attn.in_proj_weight, r.weight)
                assert torch.equal(l.self_attn.out_proj.weight, r.out.weight)
            for train in [True, False]:
                new.train(train)
                x = torch.randn(4, 8, cfg['width'])
                mask = torch.zeros(4, 8, dtype=torch.bool)
                torch.manual_seed(41)
                q = new(x, mask)
                x[:, 0] *= -2
                torch.manual_seed(41)
                z = new(x, mask)
                assert torch.equal(q[:, 1:], z[:, 1:]) and not torch.equal(q[:, 0], z[:, 0])
        r = torch.rand(3, len(FEATURES))
        inv, prod = torch.rand(3, 16, 4), torch.randint(1, 4097, (3, 16, 8))
        num = torch.rand(3, 16, 8, 2)
        inv[:, :12], prod[:, :12], prod[:, :, 5:] = 0, 0, 0
        pool.eval()
        a = torch.stack(pool(r, inv, prod, num))
        num[prod == 0] = 100
        inv[:, :12, 1:] = 100
        b = torch.stack(pool(r, inv, prod, num))
        torch.testing.assert_close(a, b)
        b.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pool.parameters())
        print(site, 'matched parameters', count(pool), 'mask and token independence OK', flush=True)


def train(site):
    path = OUT / site
    parts = path / '_parts'
    parts.mkdir(parents=True, exist_ok=True)
    d, arr = run.load(site)
    f = pd.read_csv(ROOT / 'preds/rfmplus' / site / 'features.csv', float_precision='round_trip')
    assert f[KEYS].equals(d[KEYS]) and not d.duplicated(KEYS).any()
    x = f[FEATURES].to_numpy(float)
    assert x.shape == (len(d), 12) and np.isfinite(x).all()
    val = d.loc[d.k == 2, 'y'].to_numpy()

    def fit(params, split, seed):
        return predict('HT-pool', d, arr, x, split, seed, params)

    def objective(t):
        # Same search as HT except for attention heads, which no longer exist.
        p = run.space('LSTM', t)
        assert set(p) == set(FIELDS)
        mae = float(np.mean(np.abs(fit(p, 2, 17) - val)))
        print(site, 'trial', t.number, mae, p, flush=True)
        return mae

    print(site, run.DEV, 'refits', run.SEEDS, flush=True)
    for model in NAMES:
        if (path / f'{model}.csv').exists():
            continue
        if model == NAMES[0]:
            params = fixed_config(site)
        else:
            study = optuna.create_study(study_name=model, storage=f'sqlite:///{(path / "optuna.db").as_posix()}',
                                        load_if_exists=True,
                                        sampler=optuna.samplers.TPESampler(seed=23, n_startup_trials=6))
            done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
            if done < run.TRIALS:
                study.optimize(objective, n_trials=run.TRIALS - done)
            trials = study.trials_dataframe().query("state == 'COMPLETE'")
            assert len(trials) == run.TRIALS
            report = path / f'{model}_trials.csv'
            if not report.exists():
                save_frame(trials.assign(selected=trials.number == study.best_trial.number), report)
            params = study.best_params
        print(site, model, params, flush=True)
        config = path / f'{model}.json'
        if not config.exists():
            with config.open('x', encoding='utf8') as fp:
                json.dump(params, fp)
        assert json.loads(config.read_text()) == params
        pred = d.loc[d.k >= 3, KEYS].reset_index(drop=True)
        for seed in run.SEEDS:
            fpath = parts / f'{model}_{seed}.npy'
            if not fpath.exists():
                start = time.perf_counter()
                values = fit(params, 3, seed)
                assert np.isfinite(values).all() and values.shape == (len(pred),)
                tmp = fpath.with_suffix('.tmp.npy')
                np.save(tmp, values)
                tmp.rename(fpath)
                print(site, model, seed, 'seconds', round(time.perf_counter()-start, 2), flush=True)
            pred[str(seed)] = np.load(fpath)
        pred['mean'] = pred[ev.SEEDS].mean(axis=1)
        save_frame(pred, path / f'{model}.csv')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('task', choices=['check', 'train'])
    cli.add_argument('sites', nargs='*')
    args = cli.parse_args()
    if args.task == 'check':
        check_block()
    else:
        for site in args.sites or SITES:
            assert site in SITES
            train(site)
