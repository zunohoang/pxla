"""Import the plain-background datasets: BRACOL (coffee) and Dhan-Shomadhan white subset (rice).

Both have classification labels only (no manual lesion masks). Each gets its own
manifest so the committed UCI/Sethy results are untouched:

  data/manifest_coffee.csv  BRACOL leaf images on white background, 5 classes
  data/manifest_dhan.csv    Dhan-Shomadhan white-background images, 5 classes

Train/test split is stratified by class at *group* level (seed 42). Groups are
single images unless near-duplicate thumbnails say otherwise; neither source
records plant or leaf IDs, so this is a stated limitation, not a guarantee.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.import_riceseg import Union
from src.data import FIELDS, read_manifest, write_manifest

BRACOL_DOI = 'https://doi.org/10.17632/yy2k5y8mxg.1'
DHAN_DOI = 'https://doi.org/10.17632/znsxdctwtt.1'
BRACOL_LABELS = {0: 'healthy', 1: 'leaf_miner', 2: 'rust', 3: 'brown_spot', 4: 'cercospora'}
DHAN_LABELS = {'bs': 'brown_spot', 'ls': 'leaf_scald', 'rb': 'blast', 'rt': 'tungro', 'sb': 'sheath_blight'}
NEAR_DUPLICATE = 3.0  # mean abs gray difference on 32x32 thumbnails (0-255)


def thumbnail(path):
    """32x32 gray thumbnail after EXIF orientation (phone photos mix orientations)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('L')
        im.draft('L', (256, 256))
        return np.asarray(im.resize((32, 32), Image.Resampling.BILINEAR), float)


def near_duplicate_groups(items):
    """Union items (dict with 'key','path') whose thumbnails are almost identical."""
    union = Union()
    thumbs = {i['key']: thumbnail(i['path']) for i in items}
    keys = sorted(thumbs)
    mat = np.stack([thumbs[k].ravel() for k in keys])
    merges = 0
    for a in range(len(keys)):
        diff = np.abs(mat[a+1:] - mat[a]).mean(1)
        for b in np.nonzero(diff < NEAR_DUPLICATE)[0]:
            union.join(keys[a], keys[a+1+b])
            merges += 1
        union.find(keys[a])
    return {k: union.find(k) for k in keys}, merges


def split_groups(items, groups, test_fraction, seed):
    """Stratified (by class) group-level split; returns {key: 'train'|'test'}."""
    rng = np.random.default_rng(seed)
    split = {}
    for label in sorted({i['label'] for i in items}):
        gs = sorted({groups[i['key']] for i in items if i['label'] == label})
        order = rng.permutation(len(gs))
        n_test = max(1, int(round(len(gs)*test_fraction)))
        test = {gs[j] for j in order[:n_test]}
        for i in items:
            if i['label'] == label:
                split[i['key']] = 'test' if groups[i['key']] in test else 'train'
    return split


def build_rows(items, dest_root, crop, source, license_name, test_fraction, seed, prefix):
    groups, merges = near_duplicate_groups(items)
    split = split_groups(items, groups, test_fraction, seed)
    rows = []
    for i in sorted(items, key=lambda x: (x['label'], x['key'])):
        dest = Path(dest_root) / i['label'] / Path(i['path']).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(i['path'], dest)
        rows.append(dict(id=f"{prefix}_{i['label']}_{Path(i['path']).stem}", path=dest.as_posix(), crop=crop,
                         label=i['label'], domain='plain', group=f"{prefix}_{groups[i['key']]}",
                         split=split[i['key']], leaf_mask='', lesion_mask='', source=source,
                         license=license_name))
    return rows, merges


def bracol(args):
    root = next(Path(args.bracol).glob('**/leaf'))
    table = {int(r['id']): r for r in csv.DictReader((root/'dataset.csv').open(encoding='utf-8'))}
    items, dropped = [], collections.Counter()
    for image in sorted((root/'images').glob('*.jpg'), key=lambda p: int(p.stem)):
        row = table[int(image.stem)]
        try:
            with Image.open(image) as im:
                im.load()
        except OSError:
            dropped['unreadable_or_truncated_file:' + image.name] += 1
            continue
        stress = int(row['predominant_stress'])
        if stress not in BRACOL_LABELS:
            dropped['predominant_stress_5_unresolvable'] += 1
            continue
        items.append(dict(key=f'{int(image.stem):05d}', path=image, label=BRACOL_LABELS[stress],
                          severity=int(row['severity']),
                          flags={k: int(row[k]) for k in ['miner', 'rust', 'phoma', 'cercospora']}))
    rows, merges = build_rows(items, 'data/raw/coffee', 'coffee', BRACOL_DOI, 'CC BY 4.0',
                              args.test_fraction, args.seed, 'bracol')
    write_manifest('data/manifest_coffee.csv', rows)
    read_manifest('data/manifest_coffee.csv')  # validates splits, groups, hashes
    meta = {r['id']: dict(severity=i['severity'], **i['flags'])
            for r, i in zip(rows, sorted(items, key=lambda x: (x['label'], x['key'])))}
    Path('data/bracol_severity.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    csv_rows = len(table)
    summary = dict(dataset='BRACOL leaf dataset', doi=BRACOL_DOI, license='CC BY 4.0',
                   csv_rows=csv_rows, images_present=len(items)+sum(dropped.values()),
                   missing_images_in_release=csv_rows-len(items)-sum(dropped.values()),
                   dropped=dict(dropped), used=len(items), near_duplicate_merges=merges,
                   per_class_split={l: {s: sum(r['label'] == l and r['split'] == s for r in rows)
                                        for s in ['train', 'test']} for l in BRACOL_LABELS.values()},
                   multi_stress_images=sum(sum(i['flags'].values()) > 1 for i in items),
                   limitation='No leaf/plant IDs; groups are single images. Predominant-stress labels; '
                              'multi-stress leaves keep only the predominant label. Severity bins come '
                              'from automatic segmentation, not hand masks.')
    return summary


def dhan(args):
    root = Path(args.dhan)
    items = []
    for image in sorted(root.glob('*_wb_*.jpg')):
        code, index = re.match(r'([a-z]+)_wb_(\d+)\.jpg', image.name).groups()
        items.append(dict(key=f'{code}{int(index):04d}', path=image, label=DHAN_LABELS[code]))
    rows, merges = build_rows(items, 'data/raw/dhan', 'rice', DHAN_DOI, 'CC BY 4.0',
                              args.test_fraction, args.seed, 'dhan')
    write_manifest('data/manifest_dhan.csv', rows)
    read_manifest('data/manifest_dhan.csv')
    return dict(dataset='Dhan-Shomadhan white-background subset', doi=DHAN_DOI, license='CC BY 4.0',
                used=len(items), near_duplicate_merges=merges,
                per_class_split={l: {s: sum(r['label'] == l and r['split'] == s for r in rows)
                                     for s in ['train', 'test']} for l in DHAN_LABELS.values()},
                limitation='No plant IDs; groups are single images unless thumbnails are near-identical.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bracol', type=Path, help='Folder extracted from the BRACOL Mendeley download')
    p.add_argument('--dhan', type=Path, help='Folder with Dhan-Shomadhan *_wb_*.jpg files')
    p.add_argument('--test-fraction', type=float, default=.3)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    out = {}
    if args.bracol:
        out['bracol'] = bracol(args)
    if args.dhan:
        out['dhan'] = dhan(args)
    path = Path('data/plain_provenance.json')
    old = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    old.update(out)
    path.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
