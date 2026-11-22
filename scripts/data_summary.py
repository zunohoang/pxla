"""Dataset table for report section 4.2: sources, classes, splits, sizes, licences."""
import collections
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import read_manifest


def main():
    rows = read_manifest('data/manifest.csv')
    out = {}
    for name, keep in [('UCI Rice Leaf Diseases', lambda r: 'C5R013' in r['source']),
                       ('Sethy + RiceSeg-5932', lambda r: 'fwcj7stb8r' in r['source'])]:
        sub = [r for r in rows if keep(r)]
        if not sub:
            continue
        sizes, formats = [], collections.Counter()
        for r in sub:
            with Image.open(r['path']) as im:
                sizes.append(im.size)
                formats[im.format] += 1
        w, h = np.array(sizes).T
        counts = collections.defaultdict(dict)
        for r in sub:
            counts[r['label']][r['split']] = counts[r['label']].get(r['split'], 0) + 1
        out[name] = dict(n=len(sub), source=sub[0]['source'], license=sub[0]['license'],
                         domain=sorted({r['domain'] for r in sub}), groups=len({r['group'] for r in sub}),
                         per_class_split=counts, formats=dict(formats),
                         width=dict(min=int(w.min()), median=float(np.median(w)), max=int(w.max())),
                         height=dict(min=int(h.min()), median=float(np.median(h)), max=int(h.max())),
                         leaf_masks=sum(bool(r['leaf_mask']) for r in sub),
                         lesion_masks=sum(bool(r['lesion_mask']) for r in sub))
    provenance = Path('data/sethy_riceseg_provenance.json')
    if provenance.exists():
        out['sethy_audit'] = json.loads(provenance.read_text(encoding='utf-8'))
    Path('results/data_summary.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: (v['n'], v['per_class_split']) for k, v in out.items() if 'n' in v}, ensure_ascii=False))


if __name__ == '__main__':
    main()
