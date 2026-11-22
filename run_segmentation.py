"""Chapter 4 segmentation experiments on RiceSeg-5932 lesion masks (Sethy images).

Protocol (no test-driven tuning):
1. segval: one-factor-at-a-time parameter sweep around the frozen default Config;
   a "segval-selected" config is picked only from segval scores.
2. segtest (locked): default vs segval-selected, lesion-method and leaf-method
   comparisons, preprocessing ablation, per-class results, bootstrap 95% CIs,
   lesion-fraction agreement, severity agreement and failure analysis.
3. Annotation consistency between RiceSeg masks of flipped copies of one photo.
4. Cross-dataset classification: the UCI-trained k-NN on Sethy segtest images.
5. Per-stage timing and resolution cost.

Outputs: results/segmentation.json, results/timing.json, results/cross_dataset.json
and figures results/seg_*.png.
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
from PIL import Image
from scipy import stats

from run_experiments import save_json, score_mask_row, summarise_masks, load_gt
from src.advice import RULES
from src.data import read_manifest
from src.evaluation import classification, overlap
from src.features import features
from src.model import KNN
from src.pipeline import Config, leaf_mask, lesion_mask, load_rgb, preprocess, process

SEED = 42
DEFAULT = Config()
SWEEP = {'lesion_min_distance': [0., 4., 8., 12., 16., 24., 32.],
         'clusters': [2, 3, 4, 5],
         'min_lesion_pixels': [1, 3, 10, 30],
         'preprocessing': [False, True],
         'median': [False, True],
         'lesion_close': [False, True],
         'exclude_glare': [False, True]}
LEAF_METHODS = {'hybrid (mặc định)': {}, 'hsv': dict(leaf_method='hsv'),
                'exg_otsu': dict(leaf_method='exg_otsu'), 'exg_exr': dict(leaf_method='exg_exr'),
                'hybrid SE 1x7': dict(morph_height=1, morph_width=7),
                'hybrid SE 7x1': dict(morph_height=7, morph_width=1)}
LESION_METHODS = {f'{m} K={k}': dict(lesion_method=m, clusters=k)
                  for m in ['ab_distance', 'lab_rule'] for k in [2, 3, 4]}
LESION_METHODS['otsu_a'] = dict(lesion_method='otsu_a')
COLORS = dict(main='#2a78d6', base='#898781', gt='#1baf7a', pred='#eb6834')


def _score(task):
    """Worker: (config dict, row, grabcut flag) -> record."""
    settings, row, grabcut = task
    return score_mask_row(row, Config(**settings), leaf_reference=grabcut)


def run_config(pool, rows, config, grabcut=False):
    """Score every row under one config in parallel; order preserved."""
    tasks = [(config.to_dict(), r, grabcut) for r in rows]
    return list(pool.map(_score, tasks, chunksize=4))


def bootstrap_mean(values, n=2000, seed=SEED):
    """Percentile 95% CI of the mean."""
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def compact(records, baseline=None):
    """Summary without per-image records, plus CIs and paired difference to baseline."""
    s = summarise_masks(records)
    s.pop('records')
    iou = np.array([r['iou'] for r in records])
    s['iou_ci95'] = bootstrap_mean(iou)
    s['dice_ci95'] = bootstrap_mean([r['dice'] for r in records])
    s['empty_pred'] = int(sum(r['empty_pred'] and not r['empty_gt'] for r in records))
    s['per_class_iou'] = {c: float(np.mean([r['iou'] for r in records if r['label'] == c]))
                          for c in sorted({r['label'] for r in records})}
    s['mean_seconds'] = float(np.mean([r['seconds'] for r in records]))
    if baseline is not None:
        diff = iou - np.array([r['iou'] for r in baseline])
        s['iou_diff_vs_default'] = float(diff.mean())
        s['iou_diff_ci95'] = bootstrap_mean(diff)
        s['wilcoxon_p'] = float(stats.wilcoxon(diff).pvalue) if np.any(diff) else 1.
    return s


def severity_bin(ratio):
    return int(np.searchsorted(RULES['project']['thresholds'], ratio, side='right'))


def agreement(records):
    """Lesion-fraction and severity agreement for one config's records."""
    gt = np.array([r['gt_image_fraction'] for r in records])
    pred = np.array([r['pred_image_fraction'] for r in records])
    out = dict(n=len(records), mae=float(np.abs(pred-gt).mean()), bias=float((pred-gt).mean()),
               pearson=float(stats.pearsonr(gt, pred)[0]), spearman=float(stats.spearmanr(gt, pred)[0]))
    usable = [r for r in records if r['gt_ratio_on_pred_leaf'] is not None]
    cm = np.zeros((4, 4), int)
    for r in usable:
        cm[severity_bin(r['gt_ratio_on_pred_leaf']), severity_bin(r['pred_leaf_ratio'])] += 1
    out['severity'] = dict(n=len(usable), labels=RULES['project']['labels'], confusion=cm.tolist(),
                           exact=float(np.trace(cm)/max(cm.sum(), 1)),
                           within_one=float(sum(cm[i, j] for i in range(4) for j in range(4)
                                                if abs(i-j) <= 1)/max(cm.sum(), 1)),
                           note='GT ratio = GT lesion pixels inside the predicted leaf / predicted leaf; '
                                'RiceSeg has no leaf masks.')
    return out


def failures(records):
    """Classify end-to-end failures of the default config."""
    cats = {'processing_failed': [], 'missed_all_lesions': [], 'iou_below_0_1': [], 'ok': []}
    for r in records:
        if r['processing_failed']:
            cats['processing_failed'].append(r['id'])
        elif r['empty_pred'] and not r['empty_gt']:
            cats['missed_all_lesions'].append(r['id'])
        elif r['iou'] < .1:
            cats['iou_below_0_1'].append(r['id'])
        else:
            cats['ok'].append(r['id'])
    warn = {}
    for r in records:
        for w in r['warnings']:
            key = w.split(';')[0]
            warn[key] = warn.get(key, 0) + 1
    by_class = {}
    for c in sorted({r['label'] for r in records}):
        sub = [r for r in records if r['label'] == c]
        by_class[c] = {k: sum(r['id'] in v for r in sub) for k, v in cats.items()}
    low = [r for r in records if not r['processing_failed']]
    return dict(counts={k: len(v) for k, v in cats.items()}, ids={k: v for k, v in cats.items() if k != 'ok'},
                by_class=by_class, warnings=warn,
                low_iou_precision_recall=dict(
                    precision=float(np.mean([r['precision'] for r in low if r['iou'] < .1])) if low else None,
                    recall=float(np.mean([r['recall'] for r in low if r['iou'] < .1])) if low else None))


def dihedral(a):
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        out.extend([(k, False, r), (k, True, r[:, ::-1])])
    return out


def annotation_consistency(rows, images, masks):
    """IoU between RiceSeg masks of flip/rotation copies of the same photo."""
    from scripts.import_riceseg import build_groups
    reps, _ = build_groups(images, masks)
    wanted = {Path(r['path']).name: r for r in rows}
    pairs = []
    for rep in reps:
        if rep['path'].name not in wanted:
            continue
        with Image.open(rep['path']) as im:
            base = np.asarray(im.convert('L').resize((64, 64)), float)
            size = im.size
        with Image.open(rep['mask']) as mk:
            base_mask = np.asarray(mk.convert('L')) > 127
        for path, mask in rep['members'][1:]:
            with Image.open(path) as im:
                other = np.asarray(im.convert('L').resize((64, 64)), float)
            best = min(dihedral(other), key=lambda t: np.abs(t[2]-base).mean())
            if np.abs(best[2]-base).mean() > 6:
                continue  # not a pure flip/rotation copy
            with Image.open(mask) as mk:
                m = np.asarray(mk.convert('L')) > 127
            m = np.rot90(m, best[0])
            if best[1]:
                m = m[:, ::-1]
            m = np.asarray(Image.fromarray(m.astype(np.uint8)*255).resize(size, Image.Resampling.NEAREST)) > 127
            pairs.append(dict(id=rep['path'].name, label=wanted[rep['path'].name]['label'],
                              iou=overlap(base_mask, m)['iou'], dice=overlap(base_mask, m)['dice']))
    if not pairs:
        return dict(n_pairs=0)
    iou = np.array([p['iou'] for p in pairs])
    return dict(n_pairs=len(pairs), n_images=len({p['id'] for p in pairs}), mean_iou=float(iou.mean()),
                median_iou=float(np.median(iou)), iou_ci95=bootstrap_mean(iou),
                mean_dice=float(np.mean([p['dice'] for p in pairs])),
                per_class_mean_iou={c: float(np.mean([p['iou'] for p in pairs if p['label'] == c]))
                                    for c in sorted({p['label'] for p in pairs})},
                note='Same leaf, flipped/rotated copy, mask aligned back. Disagreement here is label noise '
                     'that no algorithm can remove; it bounds the IoU achievable against these masks.')


def _features(row):
    rgb = load_rgb(row['path'], DEFAULT.max_side)
    try:
        return process(rgb, DEFAULT)['features'], None
    except ValueError as exc:
        return None, str(exc)


def cross_dataset(pool, rows, model_path='models/rice_knn.npz'):
    """UCI-trained k-NN on Sethy segtest images (domain shift + open-set check)."""
    model, _, _ = KNN.load(model_path)
    known = set(model.classes)
    out = list(pool.map(_features, rows, chunksize=4))
    preds = []
    for r, (f, err) in zip(rows, out):
        d = model.predict_details(f[None])[0] if f is not None else dict(
            label='__segmentation_failed__', vote=0., distance=None, rejected=True)
        preds.append(dict(id=r['id'], true=r['label'], known=r['label'] in known, **d))
    kn = [p for p in preds if p['known']]
    unk = [p for p in preds if not p['known']]
    labels = sorted(known)
    metrics = classification([p['true'] for p in kn], [p['label'] for p in kn], labels)
    keep = [p for p in kn if not p['rejected']]
    metrics['coverage'] = len(keep)/len(kn)
    metrics['accepted_accuracy'] = float(np.mean([p['label'] == p['true'] for p in keep])) if keep else None
    unknown = dict(n=len(unk), rejected=float(np.mean([p['rejected'] for p in unk])) if unk else None,
                   predicted={l: sum(p['label'] == l for p in unk) for l in labels + ['__segmentation_failed__']})
    return dict(model=model_path, model_classes=labels, known_classes_present=sorted({p['true'] for p in kn}),
                known=metrics, unknown_classes=unknown,
                note='Model trained on 90 UCI white-background images; tested on Sethy field images. '
                     'Blast and tungro are not in the model, so the correct behaviour is rejection.',
                predictions=preds)


def stage_timing(rows, config, model):
    """Sequential per-stage timing (ms) for the same steps as process()."""
    names = ['load_resize', 'preprocess', 'leaf_mask', 'lesion_kmeans', 'features', 'knn']
    times = {n: [] for n in names}
    for r in rows:
        t = [time.perf_counter()]
        rgb = load_rgb(r['path'], config.max_side)
        t.append(time.perf_counter())
        processed, glare = preprocess(rgb, config)
        t.append(time.perf_counter())
        try:
            leaf = leaf_mask(rgb, config)
        except ValueError:
            continue
        t.append(time.perf_counter())
        lesion, _ = lesion_mask(processed, leaf, config, ~glare)
        t.append(time.perf_counter())
        f = features(processed, leaf, lesion, ~glare)
        t.append(time.perf_counter())
        model.predict_details(f[None])
        t.append(time.perf_counter())
        for i, n in enumerate(names):
            times[n].append((t[i+1]-t[i])*1000)
    total = np.sum([times[n] for n in names], axis=0)
    summary = {n: dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)), median=float(np.median(v)),
                       p95=float(np.percentile(v, 95))) for n, v in times.items()}
    summary['total'] = dict(mean=float(total.mean()), std=float(total.std(ddof=1)),
                            median=float(np.median(total)), p95=float(np.percentile(total, 95)))
    return dict(n=len(total), stages=summary)


def figures(outdir, sweep, comparison, default_records, rows_by_id, agree):
    """Sweep small multiples, method dot plot, fraction scatter, example grid."""
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    keys = list(SWEEP)
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4))
    for ax, key in zip(axes.ravel(), keys):
        vals = sweep[key]
        x = list(range(len(vals)))
        y = [v['mean_std']['iou'][0] for v in vals]
        lo = [v['mean_std']['iou'][0]-v['iou_ci95'][0] for v in vals]
        hi = [v['iou_ci95'][1]-v['mean_std']['iou'][0] for v in vals]
        ax.errorbar(x, y, yerr=[lo, hi], fmt='o-', color=COLORS['main'], lw=2, ms=6, capsize=3)
        d = [i for i, v in enumerate(vals) if v['is_default']]
        ax.plot(d, [y[i] for i in d], 'o', ms=11, mfc='none', mec='#0b0b0b', mew=1.5)
        ax.set_xticks(x, [str(v['value']) for v in vals])
        ax.set_title(key, fontsize=9)
        ax.grid(axis='y', color='#e1e0d9', lw=.8)
    axes.ravel()[-1].axis('off')
    axes.ravel()[-1].text(0, .5, 'segval, n = 80\nĐiểm: IoU trung bình\nVạch: KTC 95% bootstrap\nVòng đen: giá trị mặc định',
                          fontsize=9, va='center')
    for ax in axes[:, 0]:
        ax.set_ylabel('IoU trung bình')
    fig.tight_layout()
    fig.savefig(outdir/'seg_param_sweep.png', dpi=170)
    plt.close(fig)

    names = list(comparison)
    fig, ax = plt.subplots(figsize=(7.5, .34*len(names)+1.2))
    for i, n in enumerate(names[::-1]):
        s = comparison[n]
        m = s['mean_std']['iou'][0]
        ax.plot(s['iou_ci95'], [i, i], color=COLORS['main'] if n != 'default' else '#0b0b0b', lw=2)
        ax.plot(m, i, 'o', color=COLORS['main'] if n != 'default' else '#0b0b0b', ms=7)
        ax.text(s['iou_ci95'][1]+.004, i, f'{m:.3f}', va='center', fontsize=8)
    ax.set_yticks(range(len(names)), names[::-1])
    ax.axvline(comparison['default']['mean_std']['iou'][0], color='#898781', ls='--', lw=1)
    ax.set_xlabel('IoU tổn thương trung bình trên segtest (n = 220), KTC 95% bootstrap')
    ax.grid(axis='x', color='#e1e0d9', lw=.8)
    fig.tight_layout()
    fig.savefig(outdir/'seg_methods.png', dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    gt = np.array([r['gt_image_fraction'] for r in default_records])*100
    pr = np.array([r['pred_image_fraction'] for r in default_records])*100
    labels = sorted({r['label'] for r in default_records})
    palette = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
    for c, col in zip(labels, palette):
        idx = [i for i, r in enumerate(default_records) if r['label'] == c]
        ax.scatter(gt[idx], pr[idx], s=18, color=col, alpha=.75, label=c, edgecolors='white', linewidths=.4)
    lim = max(gt.max(), pr.max())*1.05
    ax.plot([0, lim], [0, lim], color='#898781', ls='--', lw=1)
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel='Diện tích tổn thương GT (% ảnh)',
           ylabel='Diện tích tổn thương dự đoán (% ảnh)')
    ax.set_title(f"Spearman ρ = {agree['spearman']:.2f}, MAE = {agree['mae']*100:.2f} điểm %", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(color='#e1e0d9', lw=.8)
    fig.tight_layout()
    fig.savefig(outdir/'seg_fraction_scatter.png', dpi=170)
    plt.close(fig)

    ranked = sorted(default_records, key=lambda r: r['iou'])
    picks = ranked[-3:][::-1] + ranked[len(ranked)//2-1:len(ranked)//2+2] + ranked[:3]
    tags = ['Tốt nhất']*3 + ['Trung vị']*3 + ['Kém nhất']*3
    fig, axes = plt.subplots(len(picks), 3, figsize=(8.4, 2.5*len(picks)))
    for i, (r, tag) in enumerate(zip(picks, tags)):
        row = rows_by_id[r['id']]
        rgb = load_rgb(row['path'], DEFAULT.max_side)
        _, gt_mask = load_gt(row, rgb.shape[:2])
        try:
            pred = process(rgb, DEFAULT)['lesion']
        except ValueError:
            pred = np.zeros(rgb.shape[:2], bool)
        def tint(mask, color):
            img = rgb.astype(float).copy()
            img[mask] = .45*img[mask] + .55*np.array(color)
            return img.astype(np.uint8)
        for j, (im, t) in enumerate([(rgb, f"{tag} · {r['label']}"), (tint(gt_mask, (27, 175, 122)), 'Nhãn RiceSeg'),
                                     (tint(pred, (235, 104, 52)), f"Dự đoán · IoU {r['iou']:.2f}")]):
            axes[i, j].imshow(im)
            axes[i, j].set_title(t, fontsize=8)
            axes[i, j].axis('off')
    fig.tight_layout()
    fig.savefig(outdir/'seg_examples.png', dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', default='data/manifest.csv')
    p.add_argument('--out', default='results')
    p.add_argument('--sethy-images', type=Path, help='Original Sethy folder, for annotation consistency')
    p.add_argument('--riceseg-masks', type=Path, help='Original RiceSeg mask folder, for annotation consistency')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2)-1))
    args = p.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')  # Vietnamese config names on a cp1252 console
    outdir = Path(args.out)
    rows = [r for r in read_manifest(args.manifest) if r['lesion_mask']]
    segval = [r for r in rows if r['split'] == 'segval']
    segtest = [r for r in rows if r['split'] == 'segtest']
    if not segval or not segtest:
        raise ValueError('Need segval and segtest rows with lesion masks; run scripts/import_riceseg.py')
    rows_by_id = {r['id']: r for r in rows}
    report = dict(protocol='Parameters chosen on segval only; segtest scored once per fixed config.',
                  default_config=DEFAULT.to_dict(), n_segval=len(segval), n_segtest=len(segtest),
                  metric_notes=dict(iou='Per-image lesion IoU on the full image, averaged over images; '
                                        'processing failures count as 0.',
                                    leaf='RiceSeg has no leaf masks, so leaf IoU cannot be measured; leaf '
                                         'methods are compared through the lesion IoU they lead to.'))
    with ProcessPoolExecutor(args.workers) as pool:
        start = time.perf_counter()
        print(f'segval sweep on {len(segval)} images, {args.workers} workers', flush=True)
        sweep = {}
        for key, values in SWEEP.items():
            sweep[key] = []
            for value in values:
                cfg = replace(DEFAULT, **{key: value})
                s = compact(run_config(pool, segval, cfg))
                s.update(value=value, is_default=getattr(DEFAULT, key) == value)
                sweep[key].append(s)
            print(f'  {key}: ' + ', '.join(f"{v['value']}={v['mean_std']['iou'][0]:.3f}" for v in sweep[key]),
                  flush=True)
        best = {k: max(v, key=lambda s: (round(s['mean_std']['iou'][0], 6), s['is_default']))['value']
                for k, v in sweep.items()}
        combined = replace(DEFAULT, **best)
        default_val = compact(run_config(pool, segval, DEFAULT))
        combined_val = compact(run_config(pool, segval, combined))
        selected = combined if combined_val['mean_std']['iou'][0] > default_val['mean_std']['iou'][0] else DEFAULT
        report['segval'] = dict(sweep=sweep, best_per_factor=best, default=default_val,
                                combined=combined_val, selected_config=selected.to_dict(),
                                selected_is_default=selected == DEFAULT)
        print(f"segval default {default_val['mean_std']['iou'][0]:.3f}, combined "
              f"{combined_val['mean_std']['iou'][0]:.3f}", flush=True)

        print(f'segtest on {len(segtest)} images (locked)', flush=True)
        base = run_config(pool, segtest, DEFAULT)
        comparison = {'default': compact(base)}
        variants = {}
        if selected != DEFAULT:
            variants['segval-selected'] = selected
        variants['không tiền xử lý'] = replace(DEFAULT, preprocessing=False)
        for name, kw in LESION_METHODS.items():
            if name != 'ab_distance K=3':
                variants['lesion ' + name] = replace(DEFAULT, **kw)
        for name, kw in LEAF_METHODS.items():
            if kw:
                variants['leaf ' + name] = replace(DEFAULT, **kw)
        for name, cfg in variants.items():
            comparison[name] = compact(run_config(pool, segtest, cfg), base)
            print(f"  {name}: {comparison[name]['mean_std']['iou'][0]:.3f}", flush=True)
        comparison['leaf grabcut (OpenCV)'] = compact(run_config(pool, segtest, DEFAULT, grabcut=True), base)
        print(f"  grabcut: {comparison['leaf grabcut (OpenCV)']['mean_std']['iou'][0]:.3f}", flush=True)
        report['segtest'] = dict(comparison=comparison, default_records=base,
                                 agreement=agreement(base), failures=failures(base))
        cross = cross_dataset(pool, segtest)
        report['elapsed_minutes'] = (time.perf_counter()-start)/60
    if args.sethy_images and args.riceseg_masks:
        report['annotation_consistency'] = annotation_consistency(segtest, args.sethy_images, args.riceseg_masks)
    else:
        report['annotation_consistency'] = dict(status='skipped: pass --sethy-images and --riceseg-masks')
    save_json(outdir/'segmentation.json', report)
    save_json(outdir/'cross_dataset.json', cross)

    model, _, _ = KNN.load('models/rice_knn.npz')
    uci_test = [r for r in read_manifest(args.manifest) if r['split'] == 'test']
    timing = dict(note='Sequential, single process, same machine as environment.json.',
                  uci_test=stage_timing(uci_test, DEFAULT, model),
                  sethy_segtest=stage_timing(segtest[:60], DEFAULT, model), resolution={})
    for side in [128, 256, 384]:
        timing['resolution'][side] = stage_timing(segtest[:20], replace(DEFAULT, max_side=side), model)['stages']['total']
    save_json(outdir/'timing.json', timing)
    figures(outdir, sweep, comparison, base, rows_by_id, report['segtest']['agreement'])
    print(json.dumps(dict(default=comparison['default']['mean_std'], agreement=report['segtest']['agreement'],
                          failures=report['segtest']['failures']['counts'],
                          annotation=report['annotation_consistency'],
                          cross=dict(known=cross['known']['accuracy'], unknown_rejected=cross['unknown_classes'])),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
