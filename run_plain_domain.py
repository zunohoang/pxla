"""Segmentation behaviour on plain-background datasets (BRACOL coffee, Dhan-Shomadhan rice).

Neither dataset has manual lesion masks, so no IoU here. What can be measured:
- processing failures, warnings, leaf-area fraction, runtime;
- predicted lesion ratio per class (healthy vs diseased separation for coffee);
- agreement of the predicted lesion ratio with BRACOL's severity label
  (WEAK ground truth: BRACOL derived severity from automatic segmentation);
- sensitivity to preprocessing and to the lesion method.
Config is the frozen default; nothing is tuned here.

Outputs: results/plain_domain.json and results/plain_*.png
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from run_experiments import save_json
from src.data import read_manifest
from src.pipeline import Config, load_rgb, process

DEFAULT = Config()
# BRACOL severity bins on lesion area / leaf area (percent), upper edges.
BRACOL_EDGES = [.001, .05, .10, .15]
BRACOL_NAMES = ['khỏe (<0,1%)', 'rất thấp (0,1–5%)', 'thấp (5–10%)', 'cao (10–15%)', 'rất cao (>15%)']
VARIANTS = {'default': {}, 'no_preprocessing': dict(preprocessing=False),
            'otsu_a': dict(lesion_method='otsu_a'), 'lab_rule': dict(lesion_method='lab_rule')}


def bracol_bin(ratio):
    """BRACOL severity code for a lesion ratio: (<0.1%, 0.1-5, 5-10, 10-15, >15)."""
    return int(np.searchsorted(BRACOL_EDGES, ratio, side='right'))


def work(task):
    """Worker: one image under one config."""
    row, settings = task
    config = Config(**settings)
    start = time.perf_counter()
    try:
        out = process(load_rgb(row['path'], config.max_side), config)
    except ValueError as exc:
        return dict(id=row['id'], label=row['label'], split=row['split'], failed=True, error=str(exc),
                    seconds=time.perf_counter()-start)
    return dict(id=row['id'], label=row['label'], split=row['split'], failed=False,
                ratio=float(out['ratio']), leaf_fraction=float(out['leaf'].mean()),
                glare_fraction=float(out['glare_fraction']), warnings=[w.split(';')[0] for w in out['warnings']],
                seconds=time.perf_counter()-start)


def run(pool, rows, settings):
    return list(pool.map(work, [(r, settings) for r in rows], chunksize=4))


def auc(neg, pos):
    """P(score of a positive > score of a negative), ties count half."""
    neg, pos = np.asarray(neg), np.asarray(pos)
    return float(((pos[:, None] > neg[None]).mean() + .5*(pos[:, None] == neg[None]).mean()))


def boot(values, fn=np.mean, n=2000, seed=42):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    stat = [fn(values[rng.integers(0, len(values), len(values))]) for _ in range(n)]
    return [float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))]


def describe(records, labels):
    """Failure/warning/runtime summary plus per-class lesion-ratio statistics."""
    ok = [r for r in records if not r['failed']]
    warn = {}
    for r in ok:
        for w in r['warnings']:
            warn[w] = warn.get(w, 0) + 1
    per = {}
    for label in labels:
        v = np.array([r['ratio'] for r in ok if r['label'] == label])
        if len(v):
            per[label] = dict(n=int(len(v)), median=float(np.median(v)), q1=float(np.percentile(v, 25)),
                              q3=float(np.percentile(v, 75)), mean=float(v.mean()),
                              share_zero=float((v == 0).mean()), share_above_20=float((v > .2).mean()))
    leaf = np.array([r['leaf_fraction'] for r in ok])
    sec = np.array([r['seconds'] for r in records])
    return dict(n=len(records), failures=len(records)-len(ok), warnings=warn,
                leaf_fraction=dict(median=float(np.median(leaf)), p5=float(np.percentile(leaf, 5)),
                                   p95=float(np.percentile(leaf, 95)),
                                   share_below_3pct=float((leaf < .03).mean()), share_above_90pct=float((leaf > .9).mean()),
                                   touches_border=warn.get('Lá chạm biên ảnh', 0)/max(len(ok), 1)),
                mean_ms=float(sec.mean()*1000), std_ms=float(sec.std(ddof=1)*1000),
                per_class=per)


def severity_agreement(records, meta):
    """Predicted lesion ratio vs BRACOL severity (weak GT): rank correlation and bin agreement."""
    ok = [r for r in records if not r['failed']]
    ratio = np.array([r['ratio'] for r in ok])
    sev = np.array([meta[r['id']]['severity'] for r in ok])
    pred = np.array([bracol_bin(x) for x in ratio])
    cm = np.zeros((5, 5), int)
    for s, p in zip(sev, pred):
        cm[s, p] += 1
    diseased = sev > 0
    rho_all = stats.spearmanr(ratio, sev)
    rho_dis = stats.spearmanr(ratio[diseased], sev[diseased])
    boot_rho = boot(np.arange(len(ok)), lambda idx: stats.spearmanr(ratio[idx.astype(int)], sev[idx.astype(int)])[0], n=500)
    by_class = {}
    for label in sorted({r['label'] for r in ok}):
        m = np.array([r['label'] == label for r in ok])
        if m.sum() > 5 and len(set(sev[m])) > 1:
            by_class[label] = float(stats.spearmanr(ratio[m], sev[m])[0])
    return dict(n=len(ok), spearman_all=float(rho_all[0]), spearman_all_ci95=boot_rho,
                spearman_diseased_only=float(rho_dis[0]), n_diseased=int(diseased.sum()),
                bin_exact=float((pred == sev).mean()), bin_within_one=float((abs(pred-sev) <= 1).mean()),
                bias_bins=float((pred-sev).mean()), confusion=cm.tolist(), bin_names=BRACOL_NAMES,
                spearman_by_class=by_class,
                median_ratio_by_severity={BRACOL_NAMES[k]: float(np.median(ratio[sev == k])) for k in range(5) if (sev == k).any()},
                healthy_vs_diseased_auc=auc(ratio[sev == 0], ratio[sev > 0]) if (sev == 0).any() else None,
                note='BRACOL severity = lesion area / leaf area from automatic segmentation visually checked '
                     'by the authors. It is not manual ground truth.')


def class_auc(records, healthy='healthy'):
    ok = [r for r in records if not r['failed']]
    h = [r['ratio'] for r in ok if r['label'] == healthy]
    return {label: auc(h, [r['ratio'] for r in ok if r['label'] == label])
            for label in sorted({r['label'] for r in ok}) if label != healthy} if h else {}


def figures(outdir, tag, records, labels, meta=None):
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    ok = [r for r in records if not r['failed']]
    fig, ax = plt.subplots(figsize=(7, 4))
    data = [[r['ratio']*100 for r in ok if r['label'] == l] for l in labels]
    ax.boxplot(data, vert=False, showfliers=False, widths=.55, patch_artist=True,
               boxprops=dict(facecolor='#9ec5f4', edgecolor='#184f95'), medianprops=dict(color='#0b0b0b', lw=2))
    ax.set_yticks(range(1, len(labels)+1), [f'{l} (n={len(d)})' for l, d in zip(labels, data)])
    ax.set_xlabel('Tỷ lệ vùng nghi tổn thương dự đoán (% diện tích lá)')
    ax.grid(axis='x', color='#e1e0d9', lw=.8)
    fig.tight_layout()
    fig.savefig(outdir/f'plain_{tag}_ratio_by_class.png', dpi=170)
    plt.close(fig)
    if meta:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        sev = np.array([meta[r['id']]['severity'] for r in ok])
        ratio = np.array([r['ratio'] for r in ok])*100
        data = [ratio[sev == k] for k in range(5)]
        ax.boxplot(data, vert=True, showfliers=False, widths=.55, patch_artist=True,
                   boxprops=dict(facecolor='#9ec5f4', edgecolor='#184f95'), medianprops=dict(color='#0b0b0b', lw=2))
        ax.set_xticks(range(1, 6), [f'{BRACOL_NAMES[k]}\nn={len(d)}' for k, d in enumerate(data)], fontsize=8)
        for edge in [.1, 5, 10, 15]:
            ax.axhline(edge, color='#898781', lw=.8, ls='--')
        ax.set_ylabel('Tỷ lệ tổn thương dự đoán (% lá)')
        ax.set_xlabel('Mức độ nặng theo nhãn BRACOL')
        ax.grid(axis='y', color='#e1e0d9', lw=.8)
        fig.tight_layout()
        fig.savefig(outdir/f'plain_{tag}_severity.png', dpi=170)
        plt.close(fig)


def examples(outdir, tag, rows, groups, group_key, title):
    """One example per group (e.g. class or severity bin) with leaf and lesion overlay."""
    by = {}
    for r in rows:
        by.setdefault(group_key(r), []).append(r)
    keys = sorted(by)
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(len(keys), 3, figsize=(8.4, 2.1*len(keys)), squeeze=False)
    for i, k in enumerate(keys):
        row = by[k][int(rng.integers(len(by[k])))]
        rgb = load_rgb(row['path'], DEFAULT.max_side)
        try:
            out = process(rgb, DEFAULT)
            leaf, overlay, ratio = out['leaf'], out['overlay'], out['ratio']
        except ValueError:
            leaf, overlay, ratio = np.zeros(rgb.shape[:2], bool), rgb, float('nan')
        for j, (im, t) in enumerate([(rgb, f'{title(k)}'), (leaf, 'Mặt nạ lá'), (overlay, f'Vết nghi: {ratio*100:.1f}% lá')]):
            axes[i, j].imshow(im, cmap='gray' if j == 1 else None)
            axes[i, j].set_title(t, fontsize=8)
            axes[i, j].axis('off')
    fig.tight_layout()
    fig.savefig(outdir/f'plain_{tag}_examples.png', dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--coffee', default='data/manifest_coffee.csv')
    p.add_argument('--dhan', default='data/manifest_dhan.csv')
    p.add_argument('--out', default='results')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2)-1))
    args = p.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    outdir = Path(args.out)
    report = dict(default_config=DEFAULT.to_dict(), note='Frozen default config; no tuning on these data.')
    with ProcessPoolExecutor(args.workers) as pool:
        if Path(args.coffee).exists():
            rows = read_manifest(args.coffee)
            meta = json.loads(Path('data/bracol_severity.json').read_text(encoding='utf-8'))
            labels = ['healthy', 'leaf_miner', 'rust', 'brown_spot', 'cercospora']
            res = {}
            for name, settings in VARIANTS.items():
                rec = run(pool, rows, settings)
                res[name] = dict(summary=describe(rec, labels), severity=severity_agreement(rec, meta),
                                 healthy_vs_class_auc=class_auc(rec))
                print('coffee', name, 'spearman', round(res[name]['severity']['spearman_all'], 3),
                      'bin exact', round(res[name]['severity']['bin_exact'], 3), flush=True)
                if name == 'default':
                    base = rec
            test_only = [r for r in base if r['split'] == 'test']
            res['default']['test_split_only'] = dict(severity=severity_agreement(test_only, meta),
                                                     summary=describe(test_only, labels))
            report['coffee'] = res
            figures(outdir, 'coffee', base, labels, meta)
            sevrows = [dict(r, severity=meta[r['id']]['severity']) for r in rows]
            examples(outdir, 'coffee', sevrows, None, lambda r: r['severity'], lambda k: f'Nhãn BRACOL: {BRACOL_NAMES[k]}')
        if Path(args.dhan).exists():
            rows = read_manifest(args.dhan)
            labels = sorted({r['label'] for r in rows})
            res = {}
            for name, settings in VARIANTS.items():
                rec = run(pool, rows, settings)
                res[name] = dict(summary=describe(rec, labels))
                print('dhan', name, 'failures', res[name]['summary']['failures'], flush=True)
                if name == 'default':
                    base = rec
            report['dhan'] = res
            figures(outdir, 'dhan', base, labels)
            examples(outdir, 'dhan', rows, None, lambda r: r['label'], lambda k: k)
    save_json(outdir/'plain_domain.json', report)
    for ds in ['coffee', 'dhan']:
        if ds in report:
            d = report[ds]['default']
            print(ds, json.dumps(d['summary']['per_class'], ensure_ascii=False)[:1500])
            if 'severity' in d:
                print(json.dumps({k: v for k, v in d['severity'].items() if k != 'confusion'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
