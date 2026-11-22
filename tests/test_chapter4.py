"""Lesion-only ground truth (RiceSeg) and Sethy augmentation grouping."""
import numpy as np
from PIL import Image

from run_experiments import evaluate_masks
from scripts.import_riceseg import build_groups
from src.pipeline import Config


def leaf_image():
    image = np.full((64, 64, 3), 240, np.uint8)
    image[8:56, 12:52] = [50, 150, 45]
    image[24:34, 24:34] = [140, 80, 35]
    lesion = np.zeros((64, 64), bool)
    lesion[24:34, 24:34] = True
    return image, lesion


def test_lesion_only_ground_truth_is_scored(tmp_path):
    image, lesion = leaf_image()
    Image.fromarray(image).save(tmp_path/'img.png')
    Image.fromarray(lesion.astype(np.uint8)*255).save(tmp_path/'les.png')
    row = dict(id='a', label='brown_spot', path=str(tmp_path/'img.png'), split='segtest',
               leaf_mask='', lesion_mask=str(tmp_path/'les.png'))
    s = evaluate_masks([row], Config(preprocessing=False))
    rec = s['records'][0]
    assert s['n'] == 1 and rec['leaf_iou'] is None and rec['ratio_abs_error'] is None
    assert rec['iou'] > .8 and 0 <= rec['precision'] <= 1 and 0 <= rec['recall'] <= 1
    assert abs(rec['gt_image_fraction'] - lesion.mean()) < 1e-9
    assert 'leaf_iou' not in s['mean_std'] and s['leaf_gt_available'] == 0
    assert evaluate_masks([row], Config(), split='segval')['n'] == 0


def test_flipped_and_identical_copies_share_one_group(tmp_path):
    rng = np.random.default_rng(1)
    for folder in ['Blast']:
        (tmp_path/'img'/folder).mkdir(parents=True)
        (tmp_path/'msk'/folder).mkdir(parents=True)
    a = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
    b = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
    files = {'BLAST1_001.png': a, 'BLAST2_001.png': a[:, ::-1],  # same index, flipped
             'BLAST1_002.png': np.rot90(a).copy(),               # other index, rotated copy
             'BLAST1_003.png': b}
    for name, arr in files.items():
        Image.fromarray(arr).save(tmp_path/'img'/'Blast'/name)
        Image.fromarray(np.zeros((40, 40), np.uint8)).save(tmp_path/'msk'/'Blast'/name)
    Image.fromarray(b).save(tmp_path/'img'/'Blast'/'BLAST2_003.png')   # byte-identical to BLAST1_003
    Image.fromarray(np.zeros((40, 40), np.uint8)).save(tmp_path/'msk'/'Blast'/'BLAST2_003.png')
    reps, audit = build_groups(tmp_path/'img', tmp_path/'msk')
    assert len(reps) == 2
    assert audit['exact_duplicate_files'] == 1
    assert sorted(r['copies'] for r in reps) == [1, 3]
