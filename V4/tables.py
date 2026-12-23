"""Tables and figures for paper.py, generated from results/*.csv and cohorts/*.csv.

JLISS style: title-case captions, no table notes, two decimals for statistics,
three-decimal p-values without a leading zero, bold instead of symbols.
A cell value starting with '**' is set in bold.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'
SITES = [('UK', 'UK (Online Retail II)', '£'), ('CJ', 'CJ (Complete Journey)', '$')]
ORDER = ['History', 'BG/NBD+GG', 'RF', 'LightGBM', 'XGBoost', 'RFM-NN', 'LSTM', 'HT-orig', 'HT-seq', 'HT']
MINUS = '−'


def num(x, k=2, sign=False):
    x = 0.0 if round(x, k) == 0 else x      # no negative zero
    s = f'{x:+,.{k}f}' if sign else f'{x:,.{k}f}'
    return s.replace('-', MINUS)


def pval(p):
    return f'{p:.3f}'.lstrip('0') if p < 1 else '1.000'


def table_cohorts(table, figure, add):
    rows = [['Dataset', 'L / h (days)', 'Development origins', 'Test origins', 'Customers per test origin',
             'Test forecasts', 'Zero revenue', 'Single-invoice histories']]
    for site, label, _ in SITES:
        d = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
        t = d[d.k >= 3]
        dev = sorted(d[d.k < 3].date.unique())
        test = sorted(t.date.unique())
        n = t.groupby('date').size()
        h = {'UK': '180 / 90', 'CJ': '90 / 45'}[site]
        rows.append([label, h, f'{dev[0]} to {dev[-1]}', f'{test[0]} to {test[-1]}', f'{n.min():,}–{n.max():,}',
                     f'{len(t):,}', f'{(t.y == 0).mean():.1%}', f'{(t.invoices == 1).mean():.1%}'])
    table('Table 1. Rolling-Origin Cohorts', rows, [2.7, 1.4, 2.8, 2.8, 2.0, 2.0, 1.8, 2.0], size=8.5)


def table_audit(table, figure, add):
    a = pd.read_csv(RES / 'audit.csv')
    o = a[a.split == 42].set_index('model')
    agg = a.groupby('model').agg(MAE=('MAE', 'mean'), MAEsd=('MAE', 'std'), R2=('R2', 'mean'),
                                 R2min=('R2', 'min'), R2max=('R2', 'max'), n=('split', 'size'))
    names = {'RF': 'Random forest (RFM)', 'XGBoost': 'XGBoost (RFM)', 'History': 'Spending rate (History)',
             'Zero': 'Zero forecast', 'A0': 'HT A0: original input', 'A1': 'HT A1: first 20 pre-cutoff lines',
             'A2': 'HT A2: last 20 pre-cutoff lines', 'A3': 'HT A3: A2 with training-only scaler'}
    reported = {'RF': (1101.94, 0.2874), 'XGBoost': (1413.92, -2.0043), 'A0': (1303.57, -0.0127)}
    rows = [['Model', 'Reported MAE', 'Reported R²', 'MAE, split 42', 'R², split 42', 'MAE, mean (SD)',
             'R², mean [min, max]', 'Splits']]
    for m, label in names.items():
        r, g = o.loc[m], agg.loc[m]
        rep = reported.get(m)
        rows.append([label, num(rep[0]) if rep else '–', num(rep[1]) if rep else '–', num(r.MAE), num(r.R2),
                     f'{num(g.MAE)} ({num(g.MAEsd)})', f'{num(g.R2)} [{num(g.R2min)}, {num(g.R2max)}]', int(g.n)])
    table('Table 2. Audit of the Original Single-Cutoff Pipeline (Online Retail II, Revenue in £)', rows,
          [3.9, 1.6, 1.5, 1.6, 1.4, 2.5, 2.9, 1.1], size=8.5)


def table_main(table, figure, add):
    m = pd.concat([pd.read_csv(RES / f'{prefix}metrics.csv') for prefix in ('', 'sensitivity_')])
    s = pd.concat([pd.read_csv(RES / f'{prefix}seeds.csv') for prefix in ('', 'sensitivity_')])
    sd = s.groupby(['site', 'model']).MAE.std()
    rows = [['Data', 'Model', 'MAE', 'SD across seeds', 'RMSE', 'R²', 'Gini (×100)', 'Spearman', 'Top-decile lift',
             'Top-decile precision', 'Sales ratio']]
    for site, label, cur in SITES:
        x = m[m.site == site].set_index('model')
        c = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
        y = c[c.k >= 3].y
        x.loc['Zero', 'R2'] = 1 - (y ** 2).sum() / ((y - y.mean()) ** 2).sum()
        for k, mod in enumerate(ORDER + ['HT-ext', 'Zero']):
            if mod not in x.index:
                continue
            r = x.loc[mod]
            dash = lambda v, f=1: '–' if pd.isna(v) else num(v * f)
            rows.append([site if k == 0 else '', mod, num(r.MAE), dash(sd.get((site, mod), np.nan)), num(r.RMSE),
                         dash(r.R2), dash(r.Gini, 100), dash(r.Spearman), dash(r.Lift), dash(r.Precision), num(r.Ratio)])
    table('Table 3. Out-of-Time Accuracy on the Five Test Origins', rows, [1.2, 2.0, 1.5, 1.4, 1.8, 1.2, 1.4, 1.6, 1.4, 1.6, 1.3],
          size=8.5)


def table_tests(table, figure, add):
    t = pd.read_csv(RES / 'tests.csv')
    rows = [['Reference', 'UK MAE difference [95% interval]', 'p', 'UK Gini difference ×100 [95% interval]',
             'CJ MAE difference [95% interval]', 'p', 'CJ Gini difference ×100 [95% interval]']]
    for ref in [m for m in ORDER if m != 'HT']:
        row = [ref]
        for site, _, _ in SITES:
            r = t[(t.site == site) & (t.reference == ref)]
            if r.empty:
                row += ['–'] * 3
                continue
            r = r.iloc[0]
            row += [f'{num(r.dMAE, 2, True)} [{num(r.low)}, {num(r.high)}]', pval(r.p_holm),
                    f'{num(100 * r.dGini, 2, True)} [{num(100 * r.glow)}, {num(100 * r.ghigh)}]']
        rows.append(row)
    table('Table 4. Paired Differences Between HT and Each Reference Model', rows,
          [2.1, 3.8, 1.2, 3.4, 3.6, 1.2, 3.4], size=8)


def table_groups(table, figure, add):
    g = pd.read_csv(RES / 'groups.csv')
    cols = ['History', 'BG/NBD+GG', 'RF', 'RFM-NN', 'LSTM', 'HT-orig', 'HT-seq', 'HT']
    rows = [['Data', 'Invoices in window', 'Share of forecasts', 'Zero revenue'] + cols]
    for site, _, _ in SITES:
        for k, (_, r) in enumerate(g[g.site == site].iterrows()):
            best = min(r[c] for c in cols)
            rows.append([site if k == 0 else '', str(r.group).replace('-', '–'), f'{r.share:.1%}', f'{r.zero:.1%}'] +
                        [('**' if r[c] == best else '') + num(r[c]) for c in cols])
    table('Table 5. Mean Absolute Error by Number of Invoices in the Observation Window', rows,
          [1.0, 1.5, 1.6, 1.4] + [1.65] * len(cols), size=8.5)


def table_robust(table, figure, add):
    metrics = pd.concat([pd.read_csv(RES / f'{name}_metrics.csv')
                         for name in ('rfmplus', 'bgfull')]).set_index(['site', 'model'], verify_integrity=True)
    tests = pd.concat([pd.read_csv(RES / f'{name}_tests.csv')
                       for name in ('rfmplus', 'bgfull')])
    tests = tests[tests.target == 'HT'].set_index(['site', 'reference'], verify_integrity=True)
    rows = [['Data', 'Model', 'MAE', 'MAE difference, HT minus model [95% interval]', 'p',
             'Gini ×100', 'Gini difference ×100, HT minus model [95% interval]']]
    for site, _, _ in SITES:
        for k, model in enumerate(['RF+', 'LightGBM+', 'XGBoost+', 'RFM-NN+', 'HT+', 'BG/NBD-full']):
            r = tests.loc[site, model]
            m = metrics.loc[(site, model)]
            rows.append([site if k == 0 else '', model, num(m.MAE),
                         f'{num(r.dMAE, sign=True)} [{num(r.low)}, {num(r.high)}]', pval(r.p_holm),
                         num(100 * m.Gini),
                         f'{num(100 * r.dGini, sign=True)} [{num(100 * r.glow)}, {num(100 * r.ghigh)}]'])
    table('Table 6. Errors, Rankings and Paired Differences for the Robustness Checks', rows,
          [1.2, 2.3, 1.6, 4.4, 1.1, 1.6, 4.3], size=8.5)


def table_noattn(table, figure, add):
    m = pd.read_csv(RES / 'noattn_metrics.csv').set_index(['site', 'model'], verify_integrity=True)
    t = pd.read_csv(RES / 'noattn_tests.csv').set_index(['site', 'reference'], verify_integrity=True)
    rows = [['Data', 'Model', 'Parameters', 'MAE', 'Seed SD', 'RMSE', 'Gini (×100)',
             'MAE difference [95% interval]', 'p', 'Gini difference ×100 [95% interval]']]
    for site, _, _ in SITES:
        for model, label in [('HT+', 'HT+'), ('HT-pool', 'Matched'), ('HT-pool-tuned', 'Retuned')]:
            r = m.loc[(site, model)]
            row = [site if model == 'HT+' else '', label, f'{int(r.parameters):,}', num(r.MAE),
                   num(r.seed_sd), num(r.RMSE), num(100 * r.Gini)]
            if model == 'HT+':
                row += ['–'] * 3
            else:
                a = t.loc[(site, model)]
                assert a.target == 'HT+'
                row += [f'{num(a.dMAE, sign=True)} [{num(a.low)}, {num(a.high)}]',
                        '< .001' if a.p_holm < .001 else pval(a.p_holm),
                        f'{num(100*a.dGini, sign=True)} [{num(100*a.glow)}, {num(100*a.ghigh)}]']
            rows.append(row)
    table('Table 7. Attention Ablation with the Same Inputs at Both Retailers', rows,
          [1, 1.55, 1.7, 1.15, 1.05, 1.4, 1.1, 3.55, 1.1, 3.55], size=8)


def figure_design(table, figure, add):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, FancyArrowPatch

    stages = [
        ('Audit the UK pipeline', 'Check transaction dates', 'Repeat customer splits'),
        ('Roll forecast origins', 'UK and CJ separately', 'Fit → validate → refit'),
        ('Forecast revenue', 'Compare ten models', 'Score at five origins'),
        ('Test differences', 'Resample customers', 'Adjust p-values (Holm)'),
    ]
    fig = plt.figure(figsize=(7.05, 0.96))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 4), ylim=(0, 1))
    ax.axis('off')
    for i, (title, first, second) in enumerate(stages):
        x = i + 0.5
        color = '#284961' if i == 0 else '#155D63'
        ax.add_patch(Rectangle((x - .451, .06), .902, .88, fc='#F1F5F7', ec=color, lw=.65))
        ax.add_patch(Rectangle((x - .451, .59), .902, .35, fc=color, ec='none'))
        for y, label in [(.765, title), (.425, first), (.205, second)]:
            ax.text(x, y, label, ha='center', va='center', family='Times New Roman',
                    fontsize=9.6 if label == title else 9.1, color='white' if label == title else '#152A36',
                    weight='bold' if label == title else 'normal')
        if i:
            ax.add_patch(FancyArrowPatch((i - .047, .5), (i + .045, .5), arrowstyle='-|>',
                                         mutation_scale=9, color='#284961', shrinkA=0, shrinkB=0))
    out = RES / 'figure1.png'
    fig.savefig(out, dpi=400)
    plt.close(fig)
    figure(out, 'Fig. 1: Study Design', width=16.4)


def figure_seeds(table, figure, add):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10})
    s = pd.read_csv(RES / 'seeds.csv')
    m = pd.read_csv(RES / 'metrics.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    models = [x for x in ORDER if x in set(m.model)]
    for ax, (site, label, cur) in zip(axes, SITES):
        x = m[m.site == site].set_index('model')
        y = np.arange(len(models))
        ax.scatter([x.loc[k, 'MAE'] for k in models], y, color='#2b5c8a', zorder=3, s=22, label='Seed-averaged forecast')
        for i, k in enumerate(models):
            v = s[(s.site == site) & (s.model == k)].MAE
            if len(v):
                ax.scatter(v, [i] * len(v), color='#c0504d', s=9, alpha=0.7, zorder=2,
                           label='Single seed' if i == len(models) - 1 else None)
        ax.axvline(x.loc['BG/NBD+GG', 'MAE'], color='grey', lw=0.8, ls='--')
        ax.set_yticks(y, models if site == 'UK' else [''] * len(models))
        ax.set_xlabel(f'Mean absolute error ({cur})')
        ax.set_title(label, fontsize=10)
        ax.grid(axis='x', alpha=0.3)
    axes[1].legend(loc='lower right', fontsize=8, frameon=False)
    fig.tight_layout()
    out = RES / 'figure2.png'
    fig.savefig(out, dpi=300)
    plt.close(fig)
    figure(out, 'Fig. 2: Test Mean Absolute Error of Seed-Averaged and Single-Seed Forecasts', width=15.5)
