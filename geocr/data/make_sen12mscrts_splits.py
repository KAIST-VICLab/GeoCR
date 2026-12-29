"""Write the SEN12MS-CR-TS sequence lists ``<root>/splits/*.txt`` from the extracted dataset.

    python -m geocr.data.make_sen12mscrts_splits test --root $CR_DATASETS/SEN12MS-CR-TS
    python -m geocr.data.make_sen12mscrts_splits train --root $CR_DATASETS/SEN12MS-CR-TS

One patch gives one sequence: the target is its least cloudy acquisition, the K inputs are the
acquisitions closest to the target date, and the SAR scene is the one paired with the closest
input. Patches whose least cloudy acquisition is still cloudy are left out. Cloud coverage is the
mean s2cloudless mask under the detector settings of UnCRtainTS (``pip install s2cloudless``).

``test``   test.txt: K = 3 (near3) on the 13 test ROIs, 3,425 sequences.
           test_k1.txt ... test_k6.txt: K = 1 ... 6 on every second one of them, 1,713 sequences.
``train``  train_100.txt, train_1000.txt: near3, nested, balanced over the 35 training ROIs.
           val.txt: near3, 64 sequences of the 5 validation ROIs.
"""
from __future__ import annotations

import argparse
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from geocr.data.benchmarks import Sen12MSCRTSProvider, _read_tif

#: Official test ROIs and the validation ROIs of UnCRtainTS; every other ROI is for training.
TEST_ROIS = ("ROIs1158/106", "ROIs1868/73", "ROIs1868/100", "ROIs1868/119", "ROIs1868/142",
             "ROIs1970/20", "ROIs1970/132", "ROIs1970/139", "ROIs2017/32", "ROIs2017/63",
             "ROIs2017/103", "ROIs2017/108", "ROIs2017/140")
VAL_ROIS = ("ROIs1868/17", "ROIs1868/127", "ROIs1970/65", "ROIs2017/22", "ROIs2017/117")
MAX_COVERAGE = 1e-3                # of a clear target
TRAIN_PATCHES_PER_ROI = 30         # random candidates for the training and validation lists
_detector = None


def cloud_coverage(tif: Path) -> float:
    """Mean s2cloudless mask of a 13-band tile; a blank tile counts as fully cloudy."""
    global _detector
    if _detector is None:
        from s2cloudless import S2PixelCloudDetector
        _detector = S2PixelCloudDetector(threshold=0.4, all_bands=True, average_over=4,
                                         dilation_size=2)
    img = np.nan_to_num(np.clip(_read_tif(tif).astype(np.float32), 0, 10000))
    if img.mean() < 1e-5 and img.std() < 1e-5:
        return 1.0
    return float(_detector.get_cloud_masks(np.moveaxis(img / 10000, 0, -1)[None])[0].mean())


def near_k(roi: str, patch: int, days: list[int], coverage: list[float], k: int) -> str | None:
    """Id of the near-K sequence of one patch; None without a clear acquisition. Ties go to the
    earlier acquisition."""
    target = int(np.argmin(coverage))
    if coverage[target] > MAX_COVERAGE:
        return None
    nearest = sorted((t for t in range(len(days)) if t != target),
                     key=lambda t: (abs(days[t] - days[target]), t))
    inputs = "-".join(str(t) for t in sorted(nearest[:k]))
    return f"{roi.replace('/', '__')}__p{patch}__t{target}__in{inputs}__s{nearest[0]}"


def scan(root: Path, split: str, workers: int) -> list[tuple[str, int, list[int], list[float]]]:
    """``(roi, patch, acquisition days, coverages)`` of every candidate patch of a split."""
    rois = [f"{s.name}/{r}" for s in sorted(root.glob("ROIs*"))
            for r in sorted((p.name for p in s.iterdir() if (p / "S2").is_dir()), key=int)]
    patches = []
    for roi in rois:
        if (roi in TEST_ROIS) != (split == "test"):
            continue
        folders = sorted((root / roi / "S2").iterdir(), key=lambda p: int(p.name))
        tifs = [Sen12MSCRTSProvider.patches(f) for f in folders]
        numbers = sorted(tifs[0])
        if any(sorted(t) != numbers for t in tifs):
            raise ValueError(f"{root / roi / 'S2'}: acquisitions hold different patches")
        if split == "train":
            n = min(TRAIN_PATCHES_PER_ROI, len(numbers))
            numbers = sorted(random.Random(roi).sample(numbers, n))
        patches += [(roi, p, [t[p] for t in tifs]) for p in numbers]
    if not patches:
        raise SystemExit(f"{root}: no region of the {split} split")
    with Pool(workers) as pool:
        coverage = iter(pool.map(cloud_coverage, [f for *_, fs in patches for f in fs], 64))
    return [(roi, p, [Sen12MSCRTSProvider.acquisition_date(f).toordinal() for f in fs],
             [next(coverage) for _ in fs]) for roi, p, fs in patches]


def test_lists(patches) -> dict[str, list[str]]:
    lists = {k: [s for s in (near_k(*p, k) for p in patches) if s] for k in range(1, 7)}
    return {"test": lists[3], **{f"test_k{k}": ids[::2] for k, ids in lists.items()}}


def train_lists(patches, seed: int) -> dict[str, list[str]]:
    by_roi: dict[str, list[str]] = {}
    val = []
    for p in patches:
        sid = near_k(*p, 3)
        if sid:
            (val if p[0] in VAL_ROIS else by_roi.setdefault(p[0], [])).append(sid)
    rng = random.Random(seed)
    for ids in by_roi.values():
        rng.shuffle(ids)
    train = []
    while any(by_roi.values()):                       # one sequence per ROI in turn
        train += [by_roi[roi].pop() for roi in sorted(by_roi) if by_roi[roi]]
    rng.shuffle(val)
    return {"train_100": train[:100], "train_1000": train[:1000], "val": val[:64]}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m geocr.data.make_sen12mscrts_splits",
                                 description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split", choices=("test", "train"))
    ap.add_argument("--root", required=True, type=Path, help="holds ROIs*/<roi>/{S1,S2}/<t>/*.tif")
    ap.add_argument("--seed", type=int, default=2026, help="draw of the training sequences")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    patches = scan(a.root, a.split, a.workers)
    lists = test_lists(patches) if a.split == "test" else train_lists(patches, a.seed)
    (a.root / "splits").mkdir(exist_ok=True)
    for name, ids in lists.items():
        (a.root / "splits" / f"{name}.txt").write_text("\n".join(ids) + "\n")
        print(f"{a.root / 'splits' / name}.txt: {len(ids)}")


if __name__ == "__main__":
    main()
