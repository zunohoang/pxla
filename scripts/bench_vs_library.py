"""Bang 3.6: self-implemented NumPy vs library on the 30 UCI test images.

Morphology (cv2), 4-connected labelling (cv2), K-means a*b* (sklearn, same seeds) and k-NN on the
268 whole-leaf features (sklearn): pixel or label disagreement (%) and time per image (ms).
Output: results/bench_vs_library.json
"""
import sys, os, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, cv2
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from src.data import read_manifest
from src.pipeline import Config, load_rgb, preprocess, leaf_mask, process
from src.algorithms import cleanup, components, kmeans, rgb_to_hsv, rgb_to_lab
from src.model import KNN
from src.features import FEATURE_GROUPS

cfg = Config()
rows = [r for r in read_manifest('data/manifest.csv') if r['crop'] == 'rice']
test = [r for r in rows if r['split'] == 'test']
train = [r for r in rows if r['split'] == 'train']

def t_ms(f, rep=3):
    best = []
    for _ in range(rep):
        s = time.perf_counter(); out = f(); best.append((time.perf_counter()-s)*1000)
    return out, float(np.median(best))

res = {k: dict(diff=[], own=[], lib=[]) for k in ('morph', 'cc', 'kmeans')}
for r in test:
    rgb = load_rgb(r['path'], cfg.max_side)
    hsv = rgb_to_hsv(rgb)
    cand = ((hsv[..., 0] >= 8) & (hsv[..., 0] <= 170) & (hsv[..., 1] > .15) & (hsv[..., 2] > .06))
    # morphology: opening then closing, 3x3, zero border
    own, to = t_ms(lambda: cleanup(cand, 3))
    k = np.ones((3, 3), np.uint8)
    def lib():
        u = cand.astype(np.uint8)
        e = cv2.erode(u, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        o = cv2.dilate(e, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        d = cv2.dilate(o, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        return cv2.erode(d, k, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    ref, tl = t_ms(lib)
    res['morph']['diff'].append(float((own != ref).mean()*100)); res['morph']['own'].append(to); res['morph']['lib'].append(tl)
    # connected components, 4-neighbour: compare partitions via label co-occurrence
    (lab_o, _), to = t_ms(lambda: components(own), 1)
    (n_l, lab_l), tl = t_ms(lambda: cv2.connectedComponents(own.astype(np.uint8), connectivity=4), 1)
    pairs = set(zip(lab_o[own].tolist(), lab_l[own].tolist()))
    a = {p[0] for p in pairs}; b = {p[1] for p in pairs}
    ok = len(pairs) == len(a) == len(b)
    res['cc']['diff'].append(0.0 if ok else 100.0); res['cc']['own'].append(to); res['cc']['lib'].append(tl)
    # K-means on a*b* of leaf pixels: same k-means++ seeds, then sklearn Lloyd from those seeds
    processed, glare = preprocess(rgb, cfg)
    leaf = leaf_mask(rgb, cfg)
    x = rgb_to_lab(processed)[leaf & ~glare][:, 1:]
    rng = np.random.default_rng(cfg.seed)
    sample = x[rng.choice(len(x), min(len(x), 8000), replace=False)]
    # Both implementations start from the same k-means++ seeds (same RNG as src.algorithms.kmeans),
    # so differences can only come from the Lloyd iterations themselves.
    rng2 = np.random.default_rng(cfg.seed)
    cs = [sample[rng2.integers(len(sample))]]
    for _ in range(2):
        d = ((sample[:, None]-np.array(cs))**2).sum(-1).min(-1)
        cs.append(sample[rng2.choice(len(sample), p=d/d.sum())])
    init = np.array(cs)
    def own_km():
        _, c, _ = kmeans(sample, 3, cfg.seed, init=init)
        return ((x[:, None]-c)**2).sum(-1).argmin(-1)
    def lib_km():
        km = KMeans(3, init=init, n_init=1, max_iter=60, tol=0, algorithm='lloyd').fit(sample)
        return km.predict(x)
    lo, to = t_ms(own_km); ll, tl = t_ms(lib_km)
    # match labels by majority mapping
    m = {j: np.bincount(ll[lo == j], minlength=3).argmax() for j in range(3) if np.any(lo == j)}
    mapped = np.array([m.get(v, -1) for v in lo])
    res['kmeans']['diff'].append(float((mapped != ll).mean()*100)); res['kmeans']['own'].append(to); res['kmeans']['lib'].append(tl)

# k-NN on real 403-dim features (UCI train 90 / test 30), whole-leaf block, k = 5
def feats(rs):
    return np.array([process(load_rgb(r['path'], cfg.max_side), cfg)['features'] for r in rs]), np.array([r['label'] for r in rs])
xtr, ytr = feats(train); xte, yte = feats(test)
idx = FEATURE_GROUPS['leaf']
own = KNN(k=5, indices=idx).fit(xtr, ytr)
po, to = t_ms(lambda: own.predict(xte))
m, s = xtr[:, idx].mean(0), xtr[:, idx].std(0); s[s < 1e-8] = 1
lib = KNeighborsClassifier(5, algorithm='brute').fit((xtr[:, idx]-m)/s, ytr)
pl, tl = t_ms(lambda: lib.predict((xte[:, idx]-m)/s))
res['knn'] = dict(diff=[float((po != pl).mean()*100)], own=[to/len(xte)], lib=[tl/len(xte)])
out = {k: dict(n=len(v['diff']), diff_mean=float(np.mean(v['diff'])), diff_max=float(np.max(v['diff'])),
               own_ms=float(np.mean(v['own'])), own_sd=float(np.std(v['own'])),
               lib_ms=float(np.mean(v['lib'])), lib_sd=float(np.std(v['lib']))) for k, v in res.items()}
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else 'results/bench_vs_library.json', 'w'), indent=1)
