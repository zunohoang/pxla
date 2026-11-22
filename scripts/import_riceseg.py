"""Import Sethy rice images + RiceSeg-5932 lesion masks as segval/segtest rows.

Sethy et al. (2020) ship augmented copies (flips/rotations) of each base photo
under different filename prefixes, plus some byte-identical files. Counting the
copies as independent would inflate n and leak between segval and segtest, so:

1. files are grouped by (class, index), merged when their bytes are identical,
   and merged again when their 32x32 thumbnails match under any flip/rotation;
2. the arbitrary-angle `brownspot_rotated_*` block is excluded (cannot be
   matched to its source reliably);
3. one representative image per group is kept; groups are drawn per class with
   a fixed seed into segval (parameter choice) and segtest (final, locked).

Only the selected images and masks are copied into data/raw (gitignored).
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import merge_manifest

IMAGE_DOI = 'https://doi.org/10.17632/fwcj7stb8r.1'
MASK_DOI = 'https://doi.org/10.17632/92jc6w6mcy.1'
LABELS = {'Bacterialblight': 'bacterial_leaf_blight', 'Blast': 'blast',
          'Brownspot': 'brown_spot', 'Tungro': 'tungro'}
EXCLUDED_PREFIXES = ('brownspot_rotated',)
NEAR_DUPLICATE_THRESHOLD = 6.0  # mean abs gray difference on 32x32, 0-255 scale


def parse(path):
    """Return (prefix, index) from names such as BLAST3_017.jpg."""
    match = re.match(r'(.+?)_(\d+)$', path.stem)
    if not match:
        raise ValueError('Unexpected Sethy filename: ' + path.name)
    return match.group(1), match.group(2)


def thumbnail(path):
    """Gray 32x32 thumbnail used only for near-duplicate detection."""
    with Image.open(path) as im:
        return np.asarray(im.convert('L').resize((32, 32), Image.Resampling.BILINEAR), float)


def dihedral(a):
    """All 8 flips/rotations of a square array."""
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        out.extend([r, r[:, ::-1]])
    return out


class Union:
    """Minimal union-find for merging groups."""

    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def build_groups(image_root, mask_root):
    """Return representative records per independent group and audit counts."""
    files = sorted({p.resolve() for p in Path(image_root).rglob('*')
                    if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')})
    audit = collections.Counter()
    union, records = Union(), []
    by_hash = {}
    for path in files:
        folder = path.parent.name
        if folder not in LABELS:
            continue
        prefix, index = parse(path)
        audit['files'] += 1
        if prefix.lower().startswith(EXCLUDED_PREFIXES):
            audit['excluded_rotated_block'] += 1
            continue
        mask = Path(mask_root) / folder / path.name
        if not mask.is_file():
            audit['missing_mask'] += 1
            continue
        family = 'orig' if prefix.lower().startswith('brownspot_') else 'main'
        node = f'{folder}:{family}:{index}'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in by_hash:
            audit['exact_duplicate_files'] += 1
            union.join(node, by_hash[digest])
            continue
        by_hash[digest] = node
        union.find(node)
        records.append(dict(path=path, mask=mask, folder=folder, prefix=prefix,
                            index=index, node=node, sha256=digest))
    # One candidate per node, then merge nodes whose thumbnails match up to flips.
    first = {}
    for r in records:
        first.setdefault(r['node'], r)
    nodes = sorted(first)
    thumbs = {n: thumbnail(first[n]['path']) for n in nodes}
    for folder in LABELS:
        same = [n for n in nodes if n.startswith(folder + ':')]
        if len(same) < 2:
            continue
        base = np.stack([thumbs[n] for n in same])
        variants = np.stack([np.stack(dihedral(thumbs[n])) for n in same])  # N,8,32,32
        for i, n in enumerate(same):
            diff = np.abs(variants[i][:, None] - base[None]).mean((-1, -2)).min(0)
            diff[i] = np.inf
            for j in np.nonzero(diff < NEAR_DUPLICATE_THRESHOLD)[0]:
                if union.find(n) != union.find(same[j]):
                    audit['near_duplicate_merges'] += 1
                union.join(n, same[j])
    groups = collections.defaultdict(list)
    for r in records:
        groups[union.find(r['node'])].append(r)
    reps = []
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda r: (r['prefix'], r['index']))
        rep = dict(members[0])
        rep['group'] = 'sethy_' + key.replace(':', '_')
        rep['copies'] = len(members)
        rep['members'] = [(m['path'], m['mask']) for m in members]
        reps.append(rep)
    audit['unique_files_after_exact_dedup'] = len(records)
    audit['independent_groups'] = len(reps)
    return reps, audit


def main():
    """Select groups per class, copy files, merge rows into the manifest."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images', type=Path, required=True, help='Folder with Bacterialblight/Blast/Brownspot/Tungro')
    p.add_argument('--masks', type=Path, required=True, help='RiceSeg mask-vesrion1 folder')
    p.add_argument('--out', default='data/manifest.csv')
    p.add_argument('--segval-per-class', type=int, default=50)
    p.add_argument('--segtest-per-class', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    reps, audit = build_groups(args.images, args.masks)
    rng = np.random.default_rng(args.seed)
    rows, split_counts = [], collections.Counter()
    need = args.segval_per_class + args.segtest_per_class
    for folder, label in LABELS.items():
        pool = [r for r in reps if r['folder'] == folder]
        if len(pool) < need:
            raise ValueError(f'{folder}: only {len(pool)} independent groups, need {need}')
        order = rng.permutation(len(pool))[:need]
        for rank, idx in enumerate(order):
            r = pool[idx]
            split = 'segval' if rank < args.segval_per_class else 'segtest'
            image_dest = Path('data/raw/sethy') / label / r['path'].name
            mask_dest = Path('data/raw/riceseg') / label / r['mask'].name
            for src, dest in [(r['path'], image_dest), (r['mask'], mask_dest)]:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
            rows.append(dict(id=f'sethy_{label}_{r["path"].stem}', path=image_dest.as_posix(), crop='rice',
                             label=label, domain='field', group=r['group'], split=split,
                             leaf_mask='', lesion_mask=mask_dest.as_posix(),
                             source=f'{IMAGE_DOI} (masks {MASK_DOI})', license='CC BY 4.0'))
            split_counts[f'{label}:{split}'] += 1
    total = merge_manifest(args.out, rows)
    per_class = collections.Counter(r['folder'] for r in reps)
    Path('data/sethy_riceseg_provenance.json').write_text(json.dumps(dict(
        images=dict(title='Rice Leaf Disease Image Samples (Sethy, 2020)', doi=IMAGE_DOI, license='CC BY 4.0',
                    paper='Sethy et al. (2020) Computers and Electronics in Agriculture 175:105527'),
        masks=dict(title='RiceSeg-5932 (Zinsou & Houndji, 2025)', doi=MASK_DOI, license='CC BY 4.0',
                   note='Lesion-only masks, JPG, white lesion on black; no leaf masks.'),
        audit=dict(audit), independent_groups_per_class={LABELS[k]: v for k, v in per_class.items()},
        selection=dict(seed=args.seed, segval_per_class=args.segval_per_class,
                       segtest_per_class=args.segtest_per_class, counts=dict(split_counts)),
        near_duplicate_threshold=NEAR_DUPLICATE_THRESHOLD,
        limitation='Augmented copies are removed by index, exact hash and flip/rotation-invariant thumbnail '
                   'matching; copies altered in other ways (crop, scale, colour) may remain undetected.'),
        ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(audit), indent=2))
    print(f'Selected {len(rows)} rows; manifest now has {total} rows.')


if __name__ == '__main__':
    main()
