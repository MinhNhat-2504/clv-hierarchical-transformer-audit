"""Tables and figures for paper.py, generated from results/*.csv and cohorts/*.csv."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'
SITES = [('UK', 'UK (Online Retail II)', '£'), ('CJ', 'CJ (Complete Journey)', '$')]
ORDER = ['History', 'BG/NBD+GG', 'RF', 'LightGBM', 'XGBoost', 'RFM-NN', 'LSTM', 'HT-orig', 'HT-seq', 'HT']
MINUS = '−'


def num(x, k=2, sign=False):
    s = f'{x:+,.{k}f}' if sign else f'{x:,.{k}f}'
    return s.replace('-', MINUS)


def table_cohorts(table, figure, add):
    rows = [['Dataset', 'L / h (days)', 'Development origins', 'Test origins', 'Customers per test origin',
             'Test forecasts', 'Zero revenue', 'One invoice']]
    for site, label, _ in SITES:
        d = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
        t = d[d.k >= 3]
        dev = sorted(d[d.k < 3].date.unique())
        test = sorted(t.date.unique())
        n = t.groupby('date').size()
        h = {'UK': '180 / 90', 'CJ': '90 / 45'}[site]
        rows.append([label, h, f'{dev[0]} to {dev[-1]}', f'{test[0]} to {test[-1]}', f'{n.min():,}–{n.max():,}',
                     f'{len(t):,}', f'{(t.y == 0).mean():.1%}', f'{(t.invoices == 1).mean():.1%}'])
    table('Table 1. Rolling-origin cohorts', rows, [3.2, 1.6, 3.2, 3.2, 2.2, 1.6, 1.5, 1.5], size=9,
          note='Each test period contains five origins spaced h/2 days apart. "One invoice" is the share of test forecasts whose observation window holds a single invoice.')


def table_audit(table, figure, add):
    a = pd.read_csv(RES / 'audit.csv')
    o = a[a.split == 42].set_index('model')
    agg = a.groupby('model').agg(MAE=('MAE', 'mean'), MAEsd=('MAE', 'std'), R2=('R2', 'mean'), R2sd=('R2', 'std'),
                                 R2min=('R2', 'min'), R2max=('R2', 'max'), n=('split', 'size'))
    names = {'RF': 'Random forest (RFM)', 'XGBoost': 'XGBoost (RFM)', 'History': 'Spending rate', 'Zero': 'Zero forecast',
             'A0': 'HT A0: original input', 'A1': 'HT A1: pre-cutoff lines', 'A2': 'HT A2: last 20 lines',
             'A3': 'HT A3: A2 + train-only scaler'}
    reported = {'RF': ('1,101.94', '0.287'), 'XGBoost': ('1,413.92', MINUS + '2.004'), 'A0': ('1,303.57', MINUS + '0.013')}
    rows = [['Model', 'Reported MAE', 'Reported R²', 'MAE (split 42)', 'R² (split 42)', 'MAE, mean (SD)', 'R², mean [min, max]', 'Splits']]
    for m, label in names.items():
        r, g = o.loc[m], agg.loc[m]
        rep = reported.get(m, ('–', '–'))
        rows.append([label, rep[0], rep[1], num(r.MAE), num(r.R2, 3), f'{num(g.MAE, 0)} ({num(g.MAEsd, 0)})',
                     f'{num(g.R2, 3)} [{num(g.R2min, 2)}, {num(g.R2max, 2)}]', int(g.n)])
    table('Table 2. Audit of the original single-cutoff pipeline (Online Retail II, revenue in £)', rows,
          [3.4, 1.7, 1.7, 1.6, 1.6, 1.9, 3.0, 1.1], size=9,
          note='Reported values are those of the original student report. Split 42 is the original random 80/20 customer split; the other splits use seeds 1 to 10. The HT variants keep the student architecture and training recipe.')


def table_main(table, figure, add):
    m = pd.concat([pd.read_csv(RES / f'{prefix}metrics.csv') for prefix in ('', 'sensitivity_')])
    s = pd.concat([pd.read_csv(RES / f'{prefix}seeds.csv') for prefix in ('', 'sensitivity_')])
    sd = s.groupby(['site', 'model']).MAE.std()
    rows = [['Data', 'Model', 'MAE', 'Seed SD', 'RMSE', 'R²', 'Gini', 'Spearman', 'Lift', 'Sales ratio']]
    for site, label, cur in SITES:
        x = m[m.site == site].set_index('model')
        for k, mod in enumerate(ORDER + ['HT-ext', 'Zero']):
            if mod not in x.index:
                continue
            r = x.loc[mod]
            dash = lambda v, k=3: '–' if pd.isna(v) else num(v, k)
            rows.append([site if k == 0 else '', mod, num(r.MAE), dash(sd.get((site, mod), np.nan), 2), num(r.RMSE, 1),
                         dash(r.R2), dash(r.Gini), dash(r.Spearman), dash(r.Lift, 2), num(r.Ratio, 2)])
    table('Table 3. Out-of-time accuracy on the five test origins', rows, [1.0, 2.2, 1.5, 1.3, 1.6, 1.2, 1.2, 1.5, 1.1, 1.5],
          size=9, note='Errors are in £ (UK) or $ (CJ). Rank metrics average over origins. Seed SD measures variation in MAE across five fits. Sales ratio divides predicted by realized revenue. HT-ext is the post hoc search.')


def table_tests(table, figure, add):
    t = pd.read_csv(RES / 'tests.csv')
    rows = [['Reference', 'UK ΔMAE (95% CI)', 'Holm p', 'UK ΔGini (95% CI)', 'CJ ΔMAE (95% CI)', 'Holm p', 'CJ ΔGini (95% CI)']]
    for ref in [m for m in ORDER if m != 'HT']:
        row = [ref.replace('+GG', '\n+GG')]
        for site, _, _ in SITES:
            r = t[(t.site == site) & (t.reference == ref)]
            if r.empty:
                row += ['–'] * 3
                continue
            r = r.iloc[0]
            p = '<0.001' if r.p_holm < 0.001 else f'{r.p_holm:.3f}'
            row += [f'{num(r.dMAE, 2, True)} [{num(r.low)}, {num(r.high)}]', p,
                    f'{num(r.dGini, 3, True)} [{num(r.glow, 3)}, {num(r.ghigh, 3)}]']
        rows.append(row)
    table('Table 4. HT minus each reference: paired differences with customer-cluster bootstrap intervals', rows,
          [1.95, 3.74, 1.1, 3.5, 3.35, 1.1, 3.36], size=8.5,
          note='Negative ΔMAE and positive ΔGini favor HT. Holm-adjusted p-values come from 5,000 sign flips of customer-level error sums within each dataset.')


def table_groups(table, figure, add):
    g = pd.read_csv(RES / 'groups.csv')
    cols = ['History', 'BG/NBD+GG', 'RF', 'RFM-NN', 'HT-seq', 'HT']
    rows = [['Data', 'Invoices in window', 'Share of forecasts', 'Zero revenue'] + [c.replace('+GG', '\n+GG') for c in cols]]
    for site, _, _ in SITES:
        for k, (_, r) in enumerate(g[g.site == site].iterrows()):
            best = min(r[c] for c in cols)
            rows.append([site if k == 0 else '', r.group, f'{r.share:.1%}', f'{r.zero:.1%}'] +
                        [num(r[c]) + ('*' if r[c] == best else '') for c in cols])
    table('Table 5. MAE by number of invoices in the observation window', rows, [1.0, 1.7, 1.6, 1.5] + [1.6] * len(cols), size=9,
          note='An asterisk marks the lowest MAE in each row.')


def figure_design(table, figure, add):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, FancyArrowPatch

    stages = [
        ('Audit the UK pipeline', 'Check transaction dates', 'Repeat customer splits'),
        ('Roll forecast origins', 'UK and CJ separately', 'Fit → validate → refit'),
        ('Forecast revenue', 'Compare ten models', 'Score at five origins'),
        ('Test differences', 'Resample customers', 'Adjust MAE tests'),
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
    figure(out, 'Figure 1. Study design. The audit varies customer splits at a fixed UK cutoff. The benchmark moves the cutoff forward separately for each retailer.', width=17.8)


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
    figure(out, 'Figure 2. Test MAE in the primary benchmark. Blue points show the forecasts used for scoring, red points show individual fits, and the dashed line marks BG/NBD+GG.', width=16)
