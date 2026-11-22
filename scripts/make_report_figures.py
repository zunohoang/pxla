"""Report-ready figures for Chương 4 (Hình 4.1-4.6), Vietnamese labels, decimal commas.

Reads only existing outputs (results/segmentation.json, results/plain_coffee_severity.png)
and re-runs the frozen default pipeline on the same example images the experiment
scripts picked. No number is recomputed differently from results/*.json.

Output: results/figures_ch4/Hinh_4_<n>.png (300 dpi, sized for a 16 cm text width).
"""
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_experiments import load_gt  # noqa: E402
from src.data import read_manifest  # noqa: E402
from src.pipeline import Config, load_rgb, process  # noqa: E402

DEFAULT = Config()
OUT = ROOT/'results'/'figures_ch4'
DPI = 300
W = 6.3  # inches, ~16 cm text width
BLUE, BLACK, GRID, GREY = '#2a78d6', '#0b0b0b', '#e1e0d9', '#898781'
GT_COL, PRED_COL = (27, 175, 122), (235, 104, 52)
VN = {'bacterial_leaf_blight': 'bạc lá', 'blast': 'đạo ôn', 'brown_spot': 'đốm nâu', 'tungro': 'tungro',
      'leaf_scald': 'leaf scald', 'sheath_blight': 'khô vằn'}
DHAN_ORDER = ['blast', 'brown_spot', 'leaf_scald', 'sheath_blight', 'tungro']


def vn(x, digits=2):
    """Number with a decimal comma."""
    return f'{x:.{digits}f}'.replace('.', ',')


comma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titlesize': 8, 'savefig.dpi': DPI,
                         'savefig.bbox': 'tight', 'savefig.pad_inches': .04})


def tint(rgb, mask, color):
    img = rgb.astype(float).copy()
    img[mask] = .45*img[mask] + .55*np.array(color)
    return img.astype(np.uint8)


def fig_4_1(seg, rows_by_id):
    """Best / median / worst segtest examples, two per tier, image | GT | prediction."""
    ranked = sorted(seg['segtest']['default_records'], key=lambda r: r['iou'])
    n = len(ranked)
    tiers = [('Tốt nhất', ranked[-2:][::-1]), ('Trung vị', ranked[n//2-1:n//2+1]), ('Kém nhất', ranked[:2])]
    fig, axes = plt.subplots(3, 6, figsize=(W, 3.55))
    for i, (tier, picks) in enumerate(tiers):
        for k, r in enumerate(picks):
            row = rows_by_id[r['id']]
            rgb = load_rgb(row['path'], DEFAULT.max_side)
            _, gt = load_gt(row, rgb.shape[:2])
            try:
                pred = process(rgb, DEFAULT)['lesion']
            except ValueError:
                pred = np.zeros(rgb.shape[:2], bool)
            panels = [(rgb, f'{tier}: {VN[r["label"]]}'), (tint(rgb, gt, GT_COL), 'Nhãn RiceSeg'),
                      (tint(rgb, pred, PRED_COL), f'Dự đoán, IoU {vn(r["iou"])}')]
            for j, (im, title) in enumerate(panels):
                ax = axes[i, 3*k+j]
                ax.imshow(im)
                ax.set_title(title, fontsize=6.3, pad=2)
                ax.axis('off')
    fig.subplots_adjust(wspace=.04, hspace=.18, left=0, right=1, top=.95, bottom=0)
    # thin separator between the two example groups
    fig.add_artist(plt.Line2D([.5, .5], [0, .97], color=GREY, lw=.6))
    fig.savefig(OUT/'Hinh_4_1.png')
    plt.close(fig)


METHOD_VN = {'default': 'Mặc định', 'segval-selected': 'Chọn trên segval', 'không tiền xử lý': 'Không tiền xử lý',
             'leaf grabcut (OpenCV)': 'Lá: GrabCut (OpenCV, tham chiếu)'}


def method_label(name):
    if name in METHOD_VN:
        return METHOD_VN[name]
    if name.startswith('lesion '):
        return 'Tổn thương: ' + name[7:]
    if name.startswith('leaf '):
        return 'Lá: ' + name[5:]
    return name


def fig_4_2(seg):
    comp = seg['segtest']['comparison']
    names = list(comp)
    fig, ax = plt.subplots(figsize=(W, .26*len(names)+.75))
    base = comp['default']['mean_std']['iou'][0]
    for i, name in enumerate(names[::-1]):
        s = comp[name]
        m = s['mean_std']['iou'][0]
        col = BLACK if name == 'default' else BLUE
        ax.plot(s['iou_ci95'], [i, i], color=col, lw=1.6)
        ax.plot(m, i, 'o', color=col, ms=5)
        ax.text(s['iou_ci95'][1]+.003, i, vn(m, 3), va='center', fontsize=7)
    ax.set_yticks(range(len(names)), [method_label(n) for n in names[::-1]])
    ax.axvline(base, color=GREY, ls='--', lw=.8)
    ax.set_xlim(0, max(comp[n]['iou_ci95'][1] for n in names)+.025)
    ax.xaxis.set_major_formatter(comma)
    ax.set_xlabel(f'IoU tổn thương trung bình trên segtest (n = {seg["n_segtest"]}), khoảng tin cậy 95% bootstrap')
    ax.grid(axis='x', color=GRID, lw=.6)
    fig.savefig(OUT/'Hinh_4_2.png')
    plt.close(fig)


def fig_4_3(seg):
    recs = seg['segtest']['default_records']
    agree = seg['segtest']['agreement']
    gt = np.array([r['gt_image_fraction'] for r in recs])*100
    pr = np.array([r['pred_image_fraction'] for r in recs])*100
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    for c, col in zip(sorted({r['label'] for r in recs}), ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']):
        idx = [i for i, r in enumerate(recs) if r['label'] == c]
        ax.scatter(gt[idx], pr[idx], s=13, color=col, alpha=.8, label=VN[c].capitalize(),
                   edgecolors='white', linewidths=.3)
    lim = max(gt.max(), pr.max())*1.05
    ax.plot([0, lim], [0, lim], color=GREY, ls='--', lw=.8, label='y = x (dự đoán đúng)')
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel='Diện tích tổn thương theo nhãn RiceSeg (% ảnh)',
           ylabel='Diện tích tổn thương dự đoán (% ảnh)')
    ax.set_title(f'Spearman ρ = {vn(agree["spearman"])}; MAE = {vn(agree["mae"]*100)} điểm phần trăm')
    ax.legend(frameon=False, fontsize=7, loc='lower right')
    ax.grid(color=GRID, lw=.6)
    fig.savefig(OUT/'Hinh_4_3.png')
    plt.close(fig)


def fig_4_4():
    """(a) predicted lesion ratio per BRACOL severity bin (all 1342 processed images, default config),
    (b) one example per bin, same picks as run_plain_domain.examples (rng seed 7)."""
    from concurrent.futures import ProcessPoolExecutor
    from run_plain_domain import BRACOL_NAMES, run
    rows = read_manifest(ROOT/'data'/'manifest_coffee.csv')
    meta = json.loads((ROOT/'data'/'bracol_severity.json').read_text(encoding='utf-8'))
    with ProcessPoolExecutor() as pool:
        rec = [r for r in run(pool, rows, {}) if not r['failed']]
    sev = np.array([meta[r['id']]['severity'] for r in rec])
    ratio = np.array([r['ratio'] for r in rec])*100
    data = [ratio[sev == k] for k in range(5)]
    print('Hinh 4.4 medians per bin:', [round(float(np.median(d)), 2) for d in data], 'n', [len(d) for d in data])

    by = {}
    for r in rows:
        by.setdefault(meta[r['id']]['severity'], []).append(r)
    rng = np.random.default_rng(7)
    picks = {k: by[k][int(rng.integers(len(by[k])))] for k in sorted(by)}

    fig = plt.figure(figsize=(W, 5.6))
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.9, 2.7], hspace=.02)
    ax = top.add_subplot(111)
    top.subplots_adjust(left=.13, right=.99, top=.93, bottom=.24)
    gs = bottom.add_gridspec(3, 5, hspace=.22, wspace=.04, left=0, right=1, top=.9, bottom=0)
    ax.boxplot(data, showfliers=False, widths=.5, patch_artist=True,
               boxprops=dict(facecolor='#9ec5f4', edgecolor='#184f95'), medianprops=dict(color=BLACK, lw=1.6))
    ax.set_xticks(range(1, 6), [f'{BRACOL_NAMES[k]}\nn = {len(d)}' for k, d in enumerate(data)], fontsize=7)
    for edge in [.1, 5, 10, 15]:
        ax.axhline(edge, color=GREY, lw=.6, ls='--')
    ax.set_ylabel('Tỷ lệ tổn thương dự đoán\n(% diện tích lá)')
    ax.set_xlabel('Mức độ nặng theo nhãn BRACOL (đường đứt: ngưỡng các mức)')
    ax.grid(axis='y', color=GRID, lw=.6)
    ax.yaxis.set_major_formatter(comma)
    ax.text(-.1, 1.02, '(a)', transform=ax.transAxes, fontsize=9, fontweight='bold')
    for j, k in enumerate(sorted(picks)):
        rgb = load_rgb(picks[k]['path'], DEFAULT.max_side)
        out = process(rgb, DEFAULT)
        for i, (im, title) in enumerate([(rgb, BRACOL_NAMES[k]), (out['leaf'], 'Mặt nạ lá'),
                                         (out['overlay'], f'Vết nghi: {vn(out["ratio"]*100, 1)}% lá')]):
            a = bottom.add_subplot(gs[i, j])
            a.imshow(im, cmap='gray' if i == 1 else None)
            a.set_title(title, fontsize=6.3, pad=2)
            a.axis('off')
            if i == 0 and j == 0:
                a.text(0, 1.32, '(b)', transform=a.transAxes, fontsize=9, fontweight='bold')
    fig.savefig(OUT/'Hinh_4_5.png')
    plt.close(fig)


PARAM_VN = {'lesion_min_distance': 'Khoảng cách tâm tối thiểu', 'clusters': 'Số cụm K',
            'min_lesion_pixels': 'Số điểm ảnh tối thiểu', 'preprocessing': 'Tiền xử lý',
            'median': 'Lọc trung vị', 'lesion_close': 'Đóng vùng tổn thương',
            'exclude_glare': 'Loại vùng chói'}


def fig_4_5(seg):
    sweep = seg['segval']['sweep']
    fig, axes = plt.subplots(2, 4, figsize=(W, 3.4), sharey=True)
    for ax, key in zip(axes.ravel(), sweep):
        vals = sweep[key]
        x = list(range(len(vals)))
        y = [v['mean_std']['iou'][0] for v in vals]
        err = [[y[i]-v['iou_ci95'][0] for i, v in enumerate(vals)], [v['iou_ci95'][1]-y[i] for i, v in enumerate(vals)]]
        ax.errorbar(x, y, yerr=err, fmt='o-', color=BLUE, lw=1.4, ms=4, capsize=2, elinewidth=1)
        for i, v in enumerate(vals):
            if v['is_default']:
                ax.plot(i, y[i], 'o', ms=8, mfc='none', mec=BLACK, mew=1.1)
        ticks = [('Bật' if v['value'] else 'Tắt') if isinstance(v['value'], bool) else f'{v["value"]:g}' for v in vals]
        ax.set_xticks(x, ticks)
        ax.set_xlim(-.5, len(vals)-.5)
        ax.set_title(PARAM_VN.get(key, key), fontsize=7)
        ax.grid(axis='y', color=GRID, lw=.6)
        ax.yaxis.set_major_formatter(comma)
    last = axes.ravel()[-1]
    last.axis('off')
    last.text(.05, .5, f'segval, n = {seg["n_segval"]}\n● IoU trung bình\n│ KTC 95% bootstrap\n○ giá trị mặc định',
              fontsize=7, va='center', transform=last.transAxes)
    for ax in axes[:, 0]:
        ax.set_ylabel('IoU trung bình')
    fig.tight_layout(w_pad=.6, h_pad=.8)
    fig.savefig(OUT/'Hinh_4_6.png')
    plt.close(fig)


def fig_4_6():
    """Same picks as run_plain_domain.examples (rng seed 7, labels sorted), laid out in columns."""
    rows = read_manifest(ROOT/'data'/'manifest_dhan.csv')
    by = {}
    for r in rows:
        by.setdefault(r['label'], []).append(r)
    rng = np.random.default_rng(7)
    picks = {k: by[k][int(rng.integers(len(by[k])))] for k in sorted(by)}
    fig, axes = plt.subplots(3, len(DHAN_ORDER), figsize=(W, 5.6))
    for j, k in enumerate(DHAN_ORDER):
        rgb = load_rgb(ROOT/picks[k]['path'] if not Path(picks[k]['path']).is_absolute() else picks[k]['path'],
                       DEFAULT.max_side)
        out = process(rgb, DEFAULT)
        for i, (im, title) in enumerate([(rgb, VN[k].capitalize()), (out['leaf'], 'Mặt nạ lá'),
                                         (out['overlay'], f'Vết nghi: {vn(out["ratio"]*100, 1)}% lá')]):
            ax = axes[i, j]
            ax.imshow(im, cmap='gray' if i == 1 else None)
            ax.set_title(title, fontsize=7, pad=2)
            ax.axis('off')
    fig.subplots_adjust(wspace=.05, hspace=.1, left=0, right=1, top=.96, bottom=0)
    fig.savefig(OUT/'Hinh_4_7.png')
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    seg = json.loads((ROOT/'results'/'segmentation.json').read_text(encoding='utf-8'))
    rows_by_id = {r['id']: r for r in read_manifest(ROOT/'data'/'manifest_sethy.csv')}
    fig_4_1(seg, rows_by_id)
    fig_4_2(seg)
    fig_4_3(seg)
    # Hinh 4.4: hand-mask coffee examples, drawn by run_coffee_seg.py at the same size and dpi.
    shutil.copy(ROOT/'results'/'coffee_seg_examples.png', OUT/'Hinh_4_4.png')
    fig_4_4()  # -> Hinh_4_5 (BRACOL severity)
    fig_4_5(seg)  # -> Hinh_4_6 (segval sweep)
    fig_4_6()  # -> Hinh_4_7 (Dhan examples)
    for p in sorted(OUT.glob('*.png')):
        print(p.relative_to(ROOT))


if __name__ == '__main__':
    main()
