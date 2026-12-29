"""Predict SEN12MS-CR-TS with the checkpoints released by the UnCRtainTS authors.

    PYTHONPATH=GeoCR python GeoCR/baselines/uncrtaints/infer_released.py --repo UnCRtainTS \\
        --checkpoints checkpoints --name diagonal_1 --out outputs/sen12ms-cr-ts/uncrtaints

``--name`` is diagonal_1 (UnCRtainTS), noSAR_1 (UnCRtainTS, no SAR) or utae (U-TAE). Inputs are
prepared by the authors' ``data/dataLoader.py``: every cloudy acquisition of a sequence with its
date and, for the models with SAR, the SAR scene of the same acquisition index.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from geocr.config import DataCfg
from geocr.data.benchmarks import Sen12MSCRTSProvider


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, type=Path, help="patched UnCRtainTS clone")
    ap.add_argument("--checkpoints", required=True, type=Path,
                    help="holds <name>/conf.json and <name>/model.pth.tar")
    ap.add_argument("--name", required=True, choices=("diagonal_1", "noSAR_1", "utae"))
    ap.add_argument("--out", required=True, type=Path, help="output directory for preds/*.npy")
    ap.add_argument("--split", default="test", help="name of the split list")
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("CR_DATASETS", "CR_datasets"),
                                                      "SEN12MS-CR-TS"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    sys.path[:0] = [str(a.repo), str(a.repo / "model")]
    from data.dataLoader import S1_LAUNCH, process_MS, process_SAR, read_img, read_tif
    from parse_args import create_parser
    from src.model_utils import get_model, load_checkpoint
    from src.utils import str2list

    conf = json.loads((a.checkpoints / a.name / "conf.json").read_text())
    cfg = create_parser(mode="test").parse_args([], namespace=argparse.Namespace(**conf))
    cfg = str2list(cfg, ["encoder_widths", "decoder_widths", "out_conv"])
    cfg.experiment_name, cfg.device = a.name, a.device
    model = get_model(cfg).to(a.device)
    load_checkpoint(cfg, str(a.checkpoints), model, "model")
    model.eval()
    model.netG.eval()

    data = Sen12MSCRTSProvider(a.root, a.split, 1, 0, DataCfg())

    def load(sid: str) -> tuple[np.ndarray, list[float]]:
        roi, patch, _, inputs, _ = data.parse(sid)
        frames, days = [], []
        for t in inputs:
            tifs = [data.tif(roi, "S2", t, patch)]
            x = process_MS(read_img(read_tif(tifs[0])), "default")
            if cfg.use_sar:
                tifs.append(data.tif(roi, "S1", t, patch))
                x = np.concatenate([process_SAR(read_img(read_tif(tifs[1])), "default"), x])
            frames.append(x)
            days.append(np.mean([(data.acquisition_date(f) - S1_LAUNCH.date()).days for f in tifs]))
        return np.stack(frames), days

    (a.out / "preds").mkdir(parents=True, exist_ok=True)
    for i in range(0, len(data.ids), a.batch_size):
        sids = data.ids[i:i + a.batch_size]
        frames, days = zip(*map(load, sids))
        x = torch.from_numpy(np.stack(frames)).float().to(a.device)
        b, k, _, h, w = x.shape
        with torch.no_grad():
            model.set_input({"A": x, "B": x.new_zeros(b, 1, 13, h, w),
                             "dates": torch.tensor(days).float().to(a.device),
                             "masks": x.new_zeros(b, k, 1, h, w)})
            model.forward()
            model.get_loss_G()
            model.rescale()
        for sid, pred in zip(sids, model.fake_B[:, 0, :13].half().cpu().numpy()):
            np.save(a.out / "preds" / f"{sid}.npy", pred)
        print(f"{i + len(sids)}/{len(data.ids)}", flush=True)


if __name__ == "__main__":
    main()
