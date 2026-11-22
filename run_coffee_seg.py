"""Segmentation evaluation on manually annotated coffee leaf masks (plain background).

Data: 500 BRACOL leaf images whose pixels were labelled by hand as background / leaf /
symptom (Esgario, UFES 2019 thesis, section 4.1.3; files from github.com/esgario/lara2018,
segmentation/dataset). Colours: (0,0,0) background, (0,176,0) leaf, (255,0,0) symptom.

Nothing is tuned here: the frozen default Config and the configurations already fixed on
Sethy segval are scored once on all 500 images (none of them was used to choose a
parameter). Failures stay in the denominator. Healthy leaves have empty lesion GT, so the
strict IoU is 0 whenever anything is predicted on them; diseased-only IoU is reported too.

Outputs: data/raw/coffee_seg/{leaf,lesion}/*.png (binary masks derived 1:1 from the hand
labels), results/coffee_segmentation.json, results/coffee_seg_examples.png.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import stats

from run_experiments import load_gt, save_json, score_mask_row
from src.pipeline import Config, load_rgb, process

DEFAULT = Config()
LEAF_RGB, SYMPTOM_RGB = (0, 176, 0), (255, 0, 0)
BRACOL_EDGES = [.001, .05, .10, .15]
PROJECT_EDGES = [.01, .05, .20]


def convert(src, out):
    """Split each 3-class annotation PNG into binary leaf (leaf|symptom) and lesion masks."""
    import csv
    with open(src/'dataset.csv', encoding='utf-8') as f:
        meta = {r['id']: r for r in csv.DictReader(f)}
    names = ['healthy', 'leaf_miner', 'rust', 'brown_spot', 'cercospora', 'undetermined']
    rows = []
    for split in ['train', 'val', 'test']:
        for img in sorted((src/'images'/split).glob('*.jpg'), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem):
            ann = src/'annotations'/split/(img.stem + '_mask.png')
            if not ann.exists():
                continue
            with Image.open(img) as im:
                size = im.size
            lab = np.array(Image.open(ann).convert('RGB'))
            symptom = np.all(lab == SYMPTOM_RGB, -1)
            leaf = np.all(lab == LEAF_RGB, -1) | symptom
            if lab.shape[1::-1] != size:
                raise ValueError(f'annotation size {lab.shape[1::-1]} != image size {size}: {img}')
            other = ~(np.all(lab == 0, -1) | leaf)
            rid = f'coffeeseg_{split}_{img.stem}'
            paths = {}
            for key, m in [('leaf', leaf), ('lesion', symptom)]:
                p = out/key/f'{rid}.png'
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray((m*255).astype(np.uint8)).save(p)
                paths[key] = p
            rows.append(dict(id=rid, path=str(img), leaf_mask=str(paths['leaf']), lesion_mask=str(paths['lesion']),
                             split=split, label=names[int(meta[img.stem]['predominant_stress'])],
                             bracol_severity=int(meta[img.stem]['severity']),
                             crop='coffee', domain='plain', unknown_colour_px=int(other.sum()),
                             true_ratio=float(symptom.sum()/leaf.sum())))
    return rows


def _score(task):
    settings, row = task
    rec = score_mask_row(row, Config(**settings))
    rec['true_ratio'] = row['true_ratio']
    rec['split'] = row['split']
    rec['bracol_severity'] = row['bracol_severity']
    return rec


def bootstrap(values, n=2000, seed=42):
    v = np.asarray(values, float)
    means = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summary(recs):
    dis = [r for r in recs if not r['empty_gt']]
    hea = [r for r in recs if r['empty_gt']]
    true = np.array([r['true_ratio'] for r in recs])
    pred = np.array([r['pred_leaf_ratio'] for r in recs])
    tb, pb = np.searchsorted(BRACOL_EDGES, true, 'right'), np.searchsorted(BRACOL_EDGES, pred, 'right')
    tp_, pp_ = np.searchsorted(PROJECT_EDGES, true, 'right'), np.searchsorted(PROJECT_EDGES, pred, 'right')
    m = lambda k, rs: float(np.mean([r[k] for r in rs])) if rs else None
    return dict(
        n=len(recs), n_diseased=len(dis), n_healthy=len(hea),
        failures=sum(r['processing_failed'] for r in recs),
        leaf_iou=m('leaf_iou', recs), leaf_iou_ci95=bootstrap([r['leaf_iou'] for r in recs]),
        lesion_iou_all=m('iou', recs), lesion_iou_all_ci95=bootstrap([r['iou'] for r in recs]),
        lesion_iou_diseased=m('iou', dis), lesion_iou_diseased_ci95=bootstrap([r['iou'] for r in dis]),
        lesion_dice_diseased=m('dice', dis), precision_diseased=m('precision', dis), recall_diseased=m('recall', dis),
        diseased_iou_ge_05=int(sum(r['iou'] >= .5 for r in dis)), diseased_iou_lt_01=int(sum(r['iou'] < .1 for r in dis)),
        healthy_pred_nonzero=int(sum(not r['empty_pred'] for r in hea)),
        healthy_median_pred_ratio=float(np.median([r['pred_leaf_ratio'] for r in hea])) if hea else None,
        ratio_mae_points=float(np.abs(pred-true).mean()*100), ratio_bias_points=float((pred-true).mean()*100),
        ratio_spearman=float(stats.spearmanr(true, pred).statistic), ratio_pearson=float(stats.pearsonr(true, pred).statistic),
        median_true_ratio_diseased=float(np.median([r['true_ratio'] for r in dis])) if dis else None,
        median_pred_ratio_diseased=float(np.median([r['pred_leaf_ratio'] for r in dis])) if dis else None,
        bracol_bin_exact=float((tb == pb).mean()), bracol_bin_within_one=float((abs(tb-pb) <= 1).mean()),
        bracol_bin_majority_baseline=float(np.bincount(tb).max()/len(tb)),
        bracol_confusion=[[int(((tb == i) & (pb == j)).sum()) for j in range(5)] for i in range(5)],
        project_bin_exact=float((tp_ == pp_).mean()), project_bin_majority_baseline=float(np.bincount(tp_).max()/len(tp_)),
        per_class_lesion_iou={c: m('iou', [r for r in dis if r['label'] == c]) for c in sorted({r['label'] for r in dis})},
        per_class_n={c: sum(r['label'] == c for r in recs) for c in sorted({r['label'] for r in recs})},
        bracol_auto_vs_hand_bin_exact=float((np.array([r['bracol_severity'] for r in recs]) == tb).mean()),
        test_split_lesion_iou_diseased=m('iou', [r for r in dis if r['split'] == 'test']),
        test_split_leaf_iou=m('leaf_iou', [r for r in recs if r['split'] == 'test']),
        mean_seconds=m('seconds', recs))


def examples(recs, rows_by_id, outpath):
    dis = sorted([r for r in recs if not r['empty_gt']], key=lambda r: r['iou'])
    n = len(dis)
    picks = [('Tốt nhất', dis[-1]), ('Trung vị', dis[n//2]), ('Kém nhất', dis[0])]
    hea = [r for r in recs if r['empty_gt']]
    if hea:
        picks.append(('Lá khỏe', sorted(hea, key=lambda r: r['pred_leaf_ratio'])[len(hea)//2]))
    fig, axes = plt.subplots(len(picks), 3, figsize=(6.3, 1.22*len(picks)))
    for i, (tag, r) in enumerate(picks):
        row = rows_by_id[r['id']]
        rgb = load_rgb(row['path'], DEFAULT.max_side)
        gt_leaf, gt_les = load_gt(row, rgb.shape[:2])
        out = process(rgb, DEFAULT)

        def tint(mask, col):
            im = rgb.astype(float).copy()
            im[mask] = .45*im[mask] + .55*np.array(col)
            return im.astype(np.uint8)
        t = (f'{tag}: IoU {r["iou"]:.2f}'.replace('.', ',') if not r['empty_gt']
             else f'{tag}: dự đoán {r["pred_leaf_ratio"]*100:.1f}% lá'.replace('.', ','))
        for j, (im, title) in enumerate([(rgb, t), (tint(gt_les, (27, 175, 122)), f'Nhãn tay: {r["true_ratio"]*100:.1f}% lá'.replace('.', ',')),
                                         (tint(out['lesion'], (235, 104, 52)), f'Dự đoán: {r["pred_leaf_ratio"]*100:.1f}% lá'.replace('.', ','))]):
            axes[i, j].imshow(im)
            axes[i, j].set_title(title, fontsize=7, pad=2)
            axes[i, j].axis('off')
    fig.subplots_adjust(wspace=.04, hspace=.2, left=0, right=1, top=.96, bottom=0)
    fig.savefig(outpath, dpi=300, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', default='data/raw/coffee_seg_dl/segmentation/dataset', type=Path)
    p.add_argument('--masks', default='data/raw/coffee_seg', type=Path)
    p.add_argument('--out', default='results', type=Path)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2)-1))
    args = p.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    rows = convert(args.src, args.masks)
    rows_by_id = {r['id']: r for r in rows}
    print('images with hand masks:', len(rows), '| healthy:', sum(r['label'] == 'healthy' for r in rows),
          '| unknown-colour pixels:', sum(r['unknown_colour_px'] for r in rows), flush=True)
    seg = json.loads((args.out/'segmentation.json').read_text(encoding='utf-8'))
    configs = {'default': {}, 'no_preprocessing': dict(preprocessing=False),
               'otsu_a': dict(lesion_method='otsu_a'), 'lab_rule': dict(lesion_method='lab_rule'),
               'segval_selected (Sethy)': {k: v for k, v in seg['segval']['selected_config'].items()
                                           if v != DEFAULT.to_dict().get(k)}}
    report = dict(source='Esgario et al., github.com/esgario/lara2018 segmentation/dataset; manual pixel labels '
                         '(background/leaf/symptom), UFES 2019 thesis sec. 4.1.3',
                  protocol='All configs fixed before this run; no parameter chosen on these images.',
                  n_images=len(rows), configs={})
    base_dict = DEFAULT.to_dict()
    with ProcessPoolExecutor(args.workers) as pool:
        for name, change in configs.items():
            settings = dict(base_dict, **change)
            recs = list(pool.map(_score, [(settings, r) for r in rows], chunksize=4))
            report['configs'][name] = dict(changes=change, summary=summary(recs))
            s = report['configs'][name]['summary']
            print(f"{name:26s} leafIoU {s['leaf_iou']:.3f}  lesionIoU(dis) {s['lesion_iou_diseased']:.3f} "
                  f"P {s['precision_diseased']:.2f} R {s['recall_diseased']:.2f}  rho {s['ratio_spearman']:.3f} "
                  f"MAE {s['ratio_mae_points']:.2f}  bin {s['bracol_bin_exact']:.3f}/{s['bracol_bin_majority_baseline']:.3f}", flush=True)
            if name == 'default':
                report['default_records'] = [{k: r[k] for k in ['id', 'split', 'iou', 'dice', 'leaf_iou', 'precision', 'recall',
                                                                 'true_ratio', 'pred_leaf_ratio', 'empty_gt', 'empty_pred',
                                                                 'processing_failed']} for r in recs]
                examples(recs, rows_by_id, args.out/'coffee_seg_examples.png')
    save_json(args.out/'coffee_segmentation.json', report)


if __name__ == '__main__':
    main()
