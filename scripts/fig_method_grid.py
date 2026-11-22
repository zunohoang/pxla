"""Hinh 4.4: segmentation configs on the same input (Sethy segtest image nearest the median default
IoU, and the diseased hand-labelled coffee leaf nearest the median). Output: results/figures_ch4/Hinh_4_4_methods.png
"""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from dataclasses import replace
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from src.data import read_manifest
from src.pipeline import Config, load_rgb, process
from src.evaluation import overlap
from run_experiments import load_gt
D = Config()
CFGS = [('Mặc định', D), ('Không tiền xử lý', replace(D, preprocessing=False)),
        ('Chọn trên segval', replace(D, preprocessing=False, exclude_glare=False, min_lesion_pixels=30)),
        ('Otsu trên a*', replace(D, lesion_method='otsu_a'))]
seg = json.load(open('results/segmentation.json', encoding='utf-8'))
recs = [r for r in seg['segtest']['default_records'] if not r['processing_failed']]
med = np.median([r['iou'] for r in recs])
pick_rice = min(recs, key=lambda r: (abs(r['iou']-med), r['id']))
rows = {r['id']: r for r in read_manifest('data/manifest_sethy.csv')}
crec = json.load(open('results/coffee_segmentation.json', encoding='utf-8'))['default_records']
dis = [r for r in crec if not r['empty_gt'] and not r['processing_failed']]
cmed = np.median([r['iou'] for r in dis])
pick_cof = min(dis, key=lambda r: (abs(r['iou']-cmed), r['id']))
cid = pick_cof['id']; split, stem = cid.split('_')[1], cid.split('_')[2]
src = 'data/raw/coffee_seg_dl/segmentation/dataset'
crow = dict(id=cid, path=f'{src}/images/{split}/{stem}.jpg', leaf_mask=f'data/raw/coffee_seg/leaf/{cid}.png',
            lesion_mask=f'data/raw/coffee_seg/lesion/{cid}.png')
items = [('Lúa ngoài đồng', rows[pick_rice['id']]), ('Lá cà phê (BRACOL)', crow)]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
fig, axes = plt.subplots(2, 6, figsize=(6.3, 2.5), dpi=300)
def tint(rgb, m, col):
    im = rgb.astype(float)/255; im[m] = .4*im[m]+.6*np.array(col); return im
info = []
for i, (name, row) in enumerate(items):
    rgb = load_rgb(row['path'], 256)
    _, gt = load_gt(row, rgb.shape[:2])
    box = (slice(None), slice(None))
    if i == 1:  # zoom on the small coffee lesions
        from src.algorithms import components
        lab_, areas = components(gt); areas[0] = 0
        ys, xs = np.nonzero(lab_ == areas.argmax()); cy, cx = int(ys.mean()), int(xs.mean()); m = 30
        y0 = min(max(cy-m, 0), gt.shape[0]-2*m); x0 = min(max(cx-m, 0), gt.shape[1]-2*m)
        box = (slice(y0, y0+2*m), slice(x0, x0+2*m))
        name = 'Cà phê (phóng to)'
    panels = [(rgb[box]/255, f'{name}\nẢnh gốc'), (tint(rgb, gt, (0.1, .69, .48))[box], 'Nhãn gán tay')]
    for lab, cfg in CFGS:
        pred = process(rgb, cfg)['lesion']
        iou = overlap(pred, gt)['iou']
        panels.append((tint(rgb, pred, (.92, .41, .2))[box], f'{lab}\nIoU = {iou:.3f}'.replace('.', ',')))
        info.append(dict(image=row['id'], config=lab, iou=iou))
    for j, (im, t) in enumerate(panels):
        ax = axes[i, j]; ax.imshow(im); ax.set_title(t, fontsize=5.6, pad=2); ax.axis('off')
fig.tight_layout(pad=.3, w_pad=.3, h_pad=1.4)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else 'results/figures_ch4/Hinh_4_4_methods.png', bbox_inches='tight', pad_inches=.02); print(json.dumps(info, ensure_ascii=False, indent=0))
print('rice', pick_rice['id'], pick_rice['iou'], 'coffee', cid, pick_cof['iou'])
