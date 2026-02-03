#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
vessel_seg_train_hq.py
======================

High-quality 3D vessel segmentation training script (CTA/MRA -> vessel mask).

Goals:
- Strong baseline performance for sparse vessels using patch-based training and foreground sampling.
- Efficient training: mixed precision (AMP), multi-worker loading, caching, safe checkpointing/resume.
- Robust evaluation: Dice + Precision/Recall each validation, optional HD95.
- Optional test at the end using best checkpoint.

DATA REQUIREMENTS (MOST IMPORTANT):
- Each image MUST match its own vessel mask (same patient/scan, aligned).
- Use NIfTI (.nii/.nii.gz) or Numpy (.npy). Filenames must match between images and masks.

Expected folder layout:
  DATA/
    images/  Patient_0001.nii.gz ...
    masks/   Patient_0001.nii.gz ...

or .npy equivalents.

Run example (PowerShell):
  python vessel_seg_train_hq.py `
    --images "D:\DATA\images" `
    --masks  "D:\DATA\masks" `
    --outdir "D:\DATA\runs_vessel" `
    --model segresnet `
    --epochs 250 `
    --patch 96 96 96 `
    --roi   160 160 160 `
    --batch_size 2 `
    --num_samples 4 `
    --workers 8 `
    --cache_rate 1.0 `
    --amp

Notes:
- You cannot guarantee “100% accuracy” in real medical data; results depend on label quality,
  scan quality, and dataset size/variety. This script is designed to maximize practical performance.
- For best results: verify labels, avoid misaligned masks, and monitor validation metrics.

Dependencies:
  pip install monai nibabel numpy tqdm tensorboard
Optional:
  pip install scipy  (for HD95 metric; otherwise HD95 is skipped)

Outputs in outdir:
  checkpoints/best.pt
  checkpoints/last.pt
  tb/ (TensorBoard logs)
  config.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # tensorboard may be missing
    SummaryWriter = None
from tqdm import tqdm

from monai.data import DataLoader, Dataset, CacheDataset
from monai.inferers import sliding_window_inference
from monai.losses import DiceFocalLoss
from monai.metrics import DiceMetric, ConfusionMatrixMetric
from monai.networks.nets import SegResNet, DynUNet

from monai.transforms import (
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    Orientationd,
    RandAffined,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandGaussianNoised,
    RandScaleIntensityd,
    RandShiftIntensityd,
    ScaleIntensityRangePercentilesd,
    SpatialPadd,
    Spacingd,
    Lambdad,
)

from monai.utils import set_determinism


def _ensure_channel_first_3d(x):
    """Ensure arrays are shaped (C, D, H, W) with C=1.
    Handles inputs saved as (D,H,W) or (1,D,H,W) or (D,H,W,1).
    Works for numpy arrays, torch tensors, and MONAI MetaTensor.
    """
    # Support torch tensors / MetaTensor
    try:
        import torch
        is_torch = torch.is_tensor(x)
    except Exception:
        is_torch = False

    ndim = int(getattr(x, "ndim", 0))
    if ndim == 3:
        return x[None, ...]
    if ndim == 4:
        # already channel-first (C,D,H,W)
        if x.shape[0] in (1, 2, 3, 4) and x.shape[1] > 8 and x.shape[2] > 8 and x.shape[3] > 8:
            # If C>1 we still keep it, model in_channels must match; but most cases C==1.
            return x
        # channel-last (D,H,W,C) -> move to channel-first
        if x.shape[-1] in (1, 2, 3, 4) and x.shape[0] > 8 and x.shape[1] > 8 and x.shape[2] > 8:
            if is_torch:
                return x.permute(3, 0, 1, 2)
            import numpy as np
            return np.moveaxis(x, -1, 0)
        # ambiguous 4D: assume no channel and add
        return x[None, ...]
    if ndim == 5 and x.shape[0] == 1 and x.shape[1] in (1, 2, 3, 4):
        # e.g., (1,1,D,H,W) -> (1,D,H,W)
        return x[0, ...]
    return x



def _apply_thread_overrides(threads: int) -> None:
    """Best-effort CPU thread control for Windows + DataLoader workers.

    Sets common OMP/MKL/OpenBLAS env vars and Torch thread settings.
    Also stores the value in VSL_CPU_THREADS so DataLoader workers can apply it in worker_init_fn.
    """
    try:
        t = int(threads)
    except Exception:
        t = 0
    if t <= 0:
        return

    # Make the setting visible to worker processes (Windows spawn).
    os.environ["VSL_CPU_THREADS"] = str(t)

    # Common BLAS/OpenMP controls (apply to numpy/scipy/skimage/monai backend ops).
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[k] = str(t)

    # Torch thread controls (affects CPU ops in this process).
    try:
        torch.set_num_threads(t)
    except Exception:
        pass
    try:
        # interop threads should be small; too many can hurt
        torch.set_num_interop_threads(max(1, min(4, t // 2)))
    except Exception:
        pass


def _worker_init_threads(worker_id: int) -> None:
    """Apply thread overrides inside each DataLoader worker process."""
    t = os.environ.get("VSL_CPU_THREADS", "")
    try:
        ti = int(t)
    except Exception:
        ti = 0
    if ti > 0:
        _apply_thread_overrides(ti)


def _binarize_label_3d(x):
    """Binarize label to float32/float tensor (0/1).
    Works for numpy arrays, torch tensors, and MONAI MetaTensor.
    """
    try:
        import torch
        if torch.is_tensor(x):
            return (x > 0).float()
    except Exception:
        pass
    import numpy as np
    return (x > 0).astype(np.float32)

def _minmax01_3d(x):
    """Per-volume min-max scaling to [0,1] without percentile copies. Supports numpy or torch."""
    import numpy as _np
    import torch as _torch

    if isinstance(x, _torch.Tensor):
        # work in float32 for stability
        xt = x.float()
        finite = _torch.isfinite(xt)
        if not finite.any():
            return _torch.zeros_like(xt)
        vmin = _torch.min(xt[finite])
        vmax = _torch.max(xt[finite])
        rng = vmax - vmin
        if float(rng) < 1e-6:
            return _torch.zeros_like(xt)
        y = (xt - vmin) / (rng + 1e-6)
        y = _torch.clamp(y, 0.0, 1.0)
        return y.type_as(x)

    arr = _np.asarray(x, dtype=_np.float32)
    finite = _np.isfinite(arr)
    if not finite.any():
        return _np.zeros_like(arr, dtype=_np.float32)
    vmin = float(arr[finite].min())
    vmax = float(arr[finite].max())
    rng = vmax - vmin
    if rng < 1e-6:
        return _np.zeros_like(arr, dtype=_np.float32)
    y = (arr - vmin) / (rng + 1e-6)
    y = _np.clip(y, 0.0, 1.0)
    return y.astype(_np.float32, copy=False)



# Optional HD95 (Hausdorff distance percentile 95)
try:
    from monai.metrics import HausdorffDistanceMetric
    _HAS_HD = True
except Exception:
    _HAS_HD = False


def _is_nifti(p: Path) -> bool:
    n = p.name.lower()
    return n.endswith(".nii") or n.endswith(".nii.gz")


def _is_npy(p: Path) -> bool:
    return p.name.lower().endswith(".npy")


def _basename_no_ext(p: Path) -> str:
    n = p.name
    if n.lower().endswith(".nii.gz"):
        return n[:-7]
    if n.lower().endswith(".nii"):
        return n[:-4]
    if n.lower().endswith(".npy"):
        return n[:-4]
    return p.stem



def build_pairs_flat(images_dir: Path, masks_dir: Path) -> List[Dict[str, str]]:
    """Build paired items by matching basenames in flat folders (images/ and masks/)."""
    imgs = [p for p in images_dir.iterdir() if p.is_file() and (_is_nifti(p) or _is_npy(p))]
    msks = [p for p in masks_dir.iterdir() if p.is_file() and (_is_nifti(p) or _is_npy(p))]

    if not imgs:
        raise RuntimeError(f"No images found in {images_dir} (.nii/.nii.gz/.npy).")
    if not msks:
        raise RuntimeError(f"No masks found in {masks_dir} (.nii/.nii.gz/.npy).")

    mask_map = {_basename_no_ext(p): p for p in msks}

    items: List[Dict[str, str]] = []
    missing = 0
    for ip in sorted(imgs, key=lambda x: x.name.lower()):
        key = _basename_no_ext(ip)
        mp = mask_map.get(key)
        if mp is None:
            missing += 1
            continue
        items.append({"image": str(ip.resolve()), "label": str(mp.resolve()), "id": key})

    if not items:
        raise RuntimeError(
            "No (image, mask) pairs found. Make sure filenames match between images/ and masks/."
        )
    if missing > 0:
        print(f"[warn] {missing} images had no matching mask and were skipped.")
    print(f"[info] paired cases: {len(items)}")
    return items


def _split_keywords(s: str) -> List[str]:
    return [k.strip().lower() for k in (s or "").split(",") if k.strip()]


def _choose_by_keywords(files: List[Path], include: List[str], exclude: List[str]) -> List[Path]:
    inc = [f for f in files if any(k in f.name.lower() for k in include)]
    if exclude:
        inc = [f for f in inc if not any(k in f.name.lower() for k in exclude)]
    return inc


def build_pairs_casefolders(
    cases_dir: Path,
    case_image_glob: str = "",
    case_mask_glob: str = "",
    image_keywords: str = "img,image,cta,mra",
    mask_keywords: str = "mask,label,vessel,seg,gt",
    recursive: bool = False,
) -> List[Dict[str, str]]:
    """
    Build (image, mask) pairs from a folder layout like:

      OUTPUT_PREPROCESS_WOLF/
        CASE_A/
          CASE_A_img.npy
          CASE_A_mask.npy
        CASE_B/
          ...

    This matches what your preprocessor creates (one folder per case).
    If the filenames are not consistent, we fall back to keyword + file-size heuristics.
    """
    if not cases_dir.exists():
        raise RuntimeError(f"Cases folder not found: {cases_dir}")

    # gather case folders
    if recursive:
        case_dirs = [p for p in cases_dir.rglob("*") if p.is_dir()]
    else:
        case_dirs = [p for p in cases_dir.iterdir() if p.is_dir()]

    if not case_dirs:
        raise RuntimeError(f"No case subfolders found inside: {cases_dir}")

    img_globs = [g.strip() for g in (case_image_glob or "").replace(";", ",").split(",") if g.strip()]
    msk_globs = [g.strip() for g in (case_mask_glob or "").replace(";", ",").split(",") if g.strip()]
    img_keys = _split_keywords(image_keywords)
    msk_keys = _split_keywords(mask_keywords)

    items: List[Dict[str, str]] = []
    skipped_empty = 0
    skipped_ambig = 0

    for cd in sorted(case_dirs, key=lambda p: p.name.lower()):
        files = [p for p in cd.iterdir() if p.is_file() and (_is_nifti(p) or _is_npy(p))]
        if not files:
            skipped_empty += 1
            continue

        img: Optional[Path] = None
        msk: Optional[Path] = None

        # 1) explicit globs if provided
        if img_globs:
            cand = []
            for g in img_globs:
                cand.extend(cd.glob(g))
            cand = [p for p in cand if p.is_file() and (_is_nifti(p) or _is_npy(p))]
            if len(cand) == 1:
                img = cand[0]
            elif len(cand) > 1:
                # choose largest as image
                img = sorted(cand, key=lambda p: p.stat().st_size, reverse=True)[0]

        if msk_globs:
            cand = []
            for g in msk_globs:
                cand.extend(cd.glob(g))
            cand = [p for p in cand if p.is_file() and (_is_nifti(p) or _is_npy(p))]
            if len(cand) == 1:
                msk = cand[0]
            elif len(cand) > 1:
                # choose smallest as mask
                msk = sorted(cand, key=lambda p: p.stat().st_size)[0]

        # 2) keyword heuristic
        if img is None or msk is None:
            # mask candidates: names containing mask keywords
            msk_cand = _choose_by_keywords(files, include=msk_keys, exclude=[])
            # image candidates: names containing image keywords but NOT mask keywords
            img_cand = _choose_by_keywords(files, include=img_keys, exclude=msk_keys)

            if msk is None and len(msk_cand) == 1:
                msk = msk_cand[0]
            elif msk is None and len(msk_cand) > 1:
                msk = sorted(msk_cand, key=lambda p: p.stat().st_size)[0]

            if img is None and len(img_cand) == 1:
                img = img_cand[0]
            elif img is None and len(img_cand) > 1:
                img = sorted(img_cand, key=lambda p: p.stat().st_size, reverse=True)[0]

        # 3) fallback: if exactly two files, choose by size
        if img is None or msk is None:
            if len(files) == 2:
                a, b = sorted(files, key=lambda p: p.stat().st_size, reverse=True)
                img = img or a
                msk = msk or b
            else:
                # last resort: biggest = image, smallest = mask
                if img is None:
                    img = sorted(files, key=lambda p: p.stat().st_size, reverse=True)[0]
                if msk is None:
                    msk = sorted(files, key=lambda p: p.stat().st_size)[0]

        # sanity checks
        if img is None or msk is None or img.resolve() == msk.resolve():
            skipped_ambig += 1
            continue

        case_id = cd.name
        items.append({"image": str(img.resolve()), "label": str(msk.resolve()), "id": case_id})

    if not items:
        raise RuntimeError(
            "No (image, mask) pairs found inside case folders. "
            "If your filenames don't include 'img'/'mask', pass --case_image_glob and --case_mask_glob."
        )

    if skipped_empty:
        print(f"[warn] skipped {skipped_empty} empty case folders.")
    if skipped_ambig:
        print(f"[warn] skipped {skipped_ambig} ambiguous case folders (couldn't pick 1 image + 1 mask).")

    print(f"[info] paired cases (case folders): {len(items)}")
    return items

def split_items(items: List[Dict[str, str]], seed: int, train_frac: float, val_frac: float) -> Tuple[List, List, List]:
    r = random.Random(seed)
    items = items.copy()
    r.shuffle(items)
    n = len(items)

    n_train = max(1, int(n * train_frac))
    n_val = max(0, int(n * val_frac))
    n_test = n - n_train - n_val
    if n_test < 0:
        n_test = 0
        n_val = max(0, n - n_train)

    train_items = items[:n_train]
    val_items = items[n_train:n_train + n_val]
    test_items = items[n_train + n_val:]

    if len(val_items) == 0 and n >= 3:
        val_items = train_items[-1:]
        train_items = train_items[:-1]

    print(f"[info] split: train={len(train_items)} val={len(val_items)} test={len(test_items)}")
    return train_items, val_items, test_items



def build_transforms(
    mode: str,
    pixdim: Tuple[float, float, float],
    patch: Tuple[int, int, int],
    num_samples: int,
    preprocessed_npy: bool = False,
) -> Compose:
    """
    Modality-agnostic normalization + (optional) resampling + strong patch sampling for sparse vessels.

    If your inputs are already preprocessed arrays (.npy) (cropped/resampled to a fixed size),
    set preprocessed_npy=True to skip Orientation/Spacing/CropForeground transforms which can be
    unnecessary or problematic for .npy without spatial metadata.
    """
    keys = ["image", "label"]

    base = [
        LoadImaged(keys=keys),
        Lambdad(keys=keys, func=_ensure_channel_first_3d),
    ]

    if not preprocessed_npy:
        base += [
            Orientationd(keys=keys, axcodes="RAS"),
            Spacingd(keys=keys, pixdim=pixdim, mode=("bilinear", "nearest")),
        ]
    # Intensity handling:
    # - percentile: robust but uses np.percentile (can allocate extra memory, especially with many workers + persistent_workers).
    # - minmax: fast + low-memory, good default for already-preprocessed .npy.
    # - none: skip intensity scaling (useful if your preprocessing already normalized).
    intensity = getattr(build_transforms, "_intensity_mode", "auto")
    if intensity == "auto":
        intensity = "minmax" if preprocessed_npy else "percentile"

    if intensity == "percentile":
        base += [ScaleIntensityRangePercentilesd(keys=["image"], lower=1, upper=99, b_min=0.0, b_max=1.0, clip=True)]
    elif intensity == "minmax":
        base += [Lambdad(keys=["image"], func=_minmax01_3d)]
    elif intensity == "none":
        pass
    else:
        raise ValueError(f"Unknown intensity mode: {intensity}")

    base += [
        Lambdad(keys=["label"], func=_binarize_label_3d),
    ]

    if not preprocessed_npy:
        base += [
            CropForegroundd(keys=keys, source_key="image"),
        ]

    base += [
        SpatialPadd(keys=keys, spatial_size=patch),
        EnsureTyped(keys=keys, track_meta=True),
    ]

    if mode == "train":
        aug = [
            RandCropByPosNegLabeld(
                keys=keys,
                label_key="label",
                spatial_size=patch,
                pos=2,
                neg=1,
                num_samples=num_samples,
                image_key="image",
                image_threshold=0.0,
            ),
            RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
            RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
            RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
            RandAffined(
                keys=keys,
                prob=0.35,
                rotate_range=(0.15, 0.15, 0.15),
                scale_range=(0.10, 0.10, 0.10),
                mode=("bilinear", "nearest"),
                padding_mode="border",
            ),
            RandGaussianNoised(keys=["image"], prob=0.15, mean=0.0, std=0.01),
            RandScaleIntensityd(keys=["image"], prob=0.20, factors=0.10),
            RandShiftIntensityd(keys=["image"], prob=0.20, offsets=0.10),
        ]
        return Compose(base + aug)

    return Compose(base)

def build_model(model_name: str, in_channels: int, out_channels: int, base_channels: int) -> torch.nn.Module:
    """
    - segresnet: strong/fast baseline (default).
    - dynunet: nnU-Net-like; often very strong but heavier.
    """
    name = model_name.lower().strip()
    if name == "dynunet":
        strides = (2, 2, 2, 2)
        kernels = (3, 3, 3, 3, 3)
        return DynUNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernels,
            strides=strides,
            upsample_kernel_size=strides,
            filters=(base_channels, base_channels * 2, base_channels * 4, base_channels * 8, base_channels * 16),
            norm_name="instance",
            deep_supervision=False,
            res_block=True,
        )
    return SegResNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        init_filters=base_channels,
        dropout_prob=0.10,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
    )


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, roi: Tuple[int, int, int], overlap: float, use_amp: bool) -> Dict[str, float]:
    model.eval()

    dice_metric = DiceMetric(include_background=False, reduction="mean")
    cm_metric = ConfusionMatrixMetric(include_background=False, metric_name=("precision", "recall"), reduction="mean")
    hd_metric = HausdorffDistanceMetric(include_background=False, reduction="mean", percentile=95) if _HAS_HD else None

    for batch in loader:
        img = batch["image"].to(device)
        lab = batch["label"].to(device)

        if device.type == "cuda" and use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = sliding_window_inference(img, roi_size=roi, sw_batch_size=1, predictor=model, overlap=overlap, mode="gaussian")
        else:
            logits = sliding_window_inference(img, roi_size=roi, sw_batch_size=1, predictor=model, overlap=overlap, mode="gaussian")

        prob = torch.sigmoid(logits)
        pred = (prob > 0.5).float()

        dice_metric(y_pred=pred, y=lab)
        cm_metric(y_pred=pred, y=lab)
        if hd_metric is not None:
            try:
                hd_metric(y_pred=pred, y=lab)
            except Exception:
                pass

    dice = float(dice_metric.aggregate().item())
    dice_metric.reset()

    prec, rec = cm_metric.aggregate()
    cm_metric.reset()
    precision = float(prec.item()) if torch.is_tensor(prec) else float(prec)
    recall = float(rec.item()) if torch.is_tensor(rec) else float(rec)

    out = {"dice": dice, "precision": precision, "recall": recall}

    if hd_metric is not None:
        try:
            out["hd95_mm"] = float(hd_metric.aggregate().item())
        except Exception:
            pass
        hd_metric.reset()

    return out


def save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="", help="Root folder containing ONE subfolder per case (each case folder has image+mask files).")
    ap.add_argument("--case_image_glob", default="", help="Optional glob inside each case folder to find the image file, e.g. '*_img.npy'. Comma/semicolon-separated allowed.")
    ap.add_argument("--case_mask_glob", default="", help="Optional glob inside each case folder to find the mask file, e.g. '*_mask.npy' or '*_vessel.npy'. Comma/semicolon-separated allowed.")
    ap.add_argument("--case_image_keywords", default="img,image,cta,mra", help="Comma-separated keywords to identify the image when globs are not used.")
    ap.add_argument("--case_mask_keywords", default="mask,label,vessel,seg,gt", help="Comma-separated keywords to identify the mask when globs are not used.")
    ap.add_argument("--case_recursive", action="store_true", help="If set, search for case folders recursively under --cases.")
    ap.add_argument("--images", default="", help="Flat folder containing CTA/MRA volumes (.nii/.nii.gz/.npy)")
    ap.add_argument("--masks", default="", help="Flat folder containing vessel masks (.nii/.nii.gz/.npy)")
    ap.add_argument("--outdir", default="runs_vessel", help="Output directory for logs/checkpoints")

    ap.add_argument("--preprocessed_npy", action="store_true", help="Use transforms suitable for preprocessed .npy (skip Orientation/Spacing/CropForeground).")

    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--train_frac", type=float, default=0.80)
    ap.add_argument("--val_frac", type=float, default=0.10)

    ap.add_argument("--model", choices=["segresnet", "dynunet"], default="segresnet")
    ap.add_argument("--base_channels", type=int, default=32)

    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--batch_size", type=int, default=2, help="Batch size of volumes (each yields multiple patches)")
    ap.add_argument("--num_samples", type=int, default=4, help="Patches sampled per volume per iteration")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--max_grad_norm", type=float, default=12.0)
    ap.add_argument("--amp", action="store_true", help="Enable mixed precision AMP (GPU recommended)")
    ap.add_argument("--accum_steps", type=int, default=1, help="Gradient accumulation steps (>=1)")

    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", "--threads-per-worker", dest="threads", type=int, default=1, help="CPU threads per process (sets OMP/MKL/Torch). Keep 1 when using many workers.")
    ap.add_argument("--cache_rate", type=float, default=1.0, help="Cache rate for deterministic transforms (0..1)")
    ap.add_argument("--pixdim", type=float, nargs=3, default=[1.0, 1.0, 1.0], help="Target spacing (z y x)")
    ap.add_argument("--patch", type=int, nargs=3, default=[96, 96, 96], help="Training patch size (z y x)")
    ap.add_argument("--roi", type=int, nargs=3, default=[160, 160, 160], help="Sliding-window ROI for val/test")
    ap.add_argument("--overlap", type=float, default=0.5, help="Sliding window overlap (0..0.9)")

    ap.add_argument(
    "--intensity",
    default="auto",
    choices=["auto", "percentile", "minmax", "none"],
    help="Intensity scaling mode. 'minmax' is low-memory; 'percentile' is robust but can use more RAM with many workers.",
)
    ap.add_argument(
    "--persistent_workers",
    action="store_true",
    help="Keep DataLoader workers alive across epochs (faster, but can increase RAM usage on Windows).",
)
    ap.add_argument(
    "--prefetch_factor",
    type=int,
    default=1,
    help="Batches prefetched per worker (lower = less RAM). Only used when workers>0.",
)
    ap.add_argument(
    "--pin_memory",
    action="store_true",
    help="Enable DataLoader pin_memory (recommended on CUDA). If not set, defaults to on when device=cuda.",
)
    ap.add_argument(
    "--no_pin_memory",
    action="store_true",
    help="Disable DataLoader pin_memory even if device=cuda.",
)
    ap.add_argument("--save_every", type=int, default=5, help="Save an epoch checkpoint every N epochs (also updates last.pt)")
    ap.add_argument("--val_every", type=int, default=15, help="Run validation every N epochs")
    ap.add_argument("--test_at_end", action="store_true", help="Evaluate test set at end using best checkpoint")
    ap.add_argument("--resume", default="", help="Path to checkpoint (.pt) to resume from (best.pt or last.pt)")

    args = ap.parse_args()

    _apply_thread_overrides(int(args.threads))
    build_transforms._intensity_mode = str(args.intensity)
    # Data layout: either case-folders (your OUTPUT_PREPROCESS_WOLF style) OR flat images/masks folders.
    if args.cases:
        cases_dir = Path(args.cases)
        if not cases_dir.exists():
            raise SystemExit(f"Cases folder not found: {cases_dir}")
    else:
        if (not args.images) or (not args.masks):
            raise SystemExit("Provide either --cases <root_with_case_folders> OR both --images <images_dir> and --masks <masks_dir>.")
        images_dir = Path(args.images)
        masks_dir = Path(args.masks)
        if not images_dir.exists():
            raise SystemExit(f"Images folder not found: {images_dir}")
        if not masks_dir.exists():
            raise SystemExit(f"Masks folder not found: {masks_dir}")

    outdir = Path(args.outdir)
    ckpt_dir = outdir / "checkpoints"
    tb_dir = outdir / "tb"
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    (outdir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    # Reproducibility + speed
    set_determinism(seed=int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # DataLoader pin_memory behavior (Windows-friendly)
    if bool(getattr(args, "no_pin_memory", False)):
        pin_mem = False
    elif bool(getattr(args, "pin_memory", False)):
        pin_mem = True
    else:
        pin_mem = (device.type == "cuda")
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda":
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass

    print(f"[info] device={device} hd95={'on' if _HAS_HD else 'off'}")

    if args.cases:
        items = build_pairs_casefolders(
            Path(args.cases),
            case_image_glob=args.case_image_glob,
            case_mask_glob=args.case_mask_glob,
            image_keywords=args.case_image_keywords,
            mask_keywords=args.case_mask_keywords,
            recursive=bool(args.case_recursive),
        )
    else:
        items = build_pairs_flat(images_dir, masks_dir)
    train_items, val_items, test_items = split_items(items, int(args.seed), float(args.train_frac), float(args.val_frac))

    pixdim = tuple(float(x) for x in args.pixdim)
    patch = tuple(int(x) for x in args.patch)
    roi = tuple(int(x) for x in args.roi)
    num_samples = int(args.num_samples)

    train_tfms = build_transforms("train", pixdim=pixdim, patch=patch, num_samples=num_samples, preprocessed_npy=bool(args.preprocessed_npy))
    val_tfms = build_transforms("val", pixdim=pixdim, patch=patch, num_samples=num_samples, preprocessed_npy=bool(args.preprocessed_npy))

    cache_rate = max(0.0, min(1.0, float(args.cache_rate)))
    train_ds = CacheDataset(train_items, transform=train_tfms, cache_rate=cache_rate, num_workers=0) if cache_rate > 0 else Dataset(train_items, transform=train_tfms)
    val_ds = CacheDataset(val_items, transform=val_tfms, cache_rate=cache_rate, num_workers=0) if (val_items and cache_rate > 0) else (Dataset(val_items, transform=val_tfms) if val_items else None)
    test_ds = CacheDataset(test_items, transform=val_tfms, cache_rate=cache_rate, num_workers=0) if (test_items and cache_rate > 0) else (Dataset(test_items, transform=val_tfms) if test_items else None)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.workers),
        worker_init_fn=_worker_init_threads,
        pin_memory=pin_mem,
        persistent_workers=bool(args.persistent_workers) and (int(args.workers) > 0),
        **({"prefetch_factor": int(args.prefetch_factor)} if int(args.workers) > 0 else {}),
    )

    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=max(0, int(args.workers) // 2),
            worker_init_fn=_worker_init_threads,
            pin_memory=pin_mem,
            persistent_workers=bool(args.persistent_workers) and (max(0, int(args.workers) // 2) > 0),
        **({"prefetch_factor": int(args.prefetch_factor)} if max(0, int(args.workers) // 2) > 0 else {}),
        )

    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(
            test_ds,
            batch_size=1,
            shuffle=False,
            num_workers=max(0, int(args.workers) // 2),
            worker_init_fn=_worker_init_threads,
            pin_memory=pin_mem,
            persistent_workers=bool(args.persistent_workers) and (max(0, int(args.workers) // 2) > 0),
        **({"prefetch_factor": int(args.prefetch_factor)} if max(0, int(args.workers) // 2) > 0 else {}),
        )

    model = build_model(str(args.model), in_channels=1, out_channels=1, base_channels=int(args.base_channels)).to(device)

    loss_fn = DiceFocalLoss(
        sigmoid=True,
        squared_pred=True,
        reduction="mean",
        lambda_dice=1.0,
        lambda_focal=1.0,
        gamma=2.0,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(args.epochs))

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    writer = SummaryWriter(log_dir=str(tb_dir)) if SummaryWriter is not None else None

    # Resume (optional)
    start_epoch = 1
    best_val_dice = -1.0
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"

    if args.resume:
        rp = Path(args.resume)
        if not rp.exists():
            raise SystemExit(f"Resume checkpoint not found: {rp}")
        ckpt = torch.load(str(rp), map_location="cpu")
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler"])
            if "scaler" in ckpt and use_amp and ckpt["scaler"] is not None:
                try:
                    scaler.load_state_dict(ckpt["scaler"])
                except Exception:
                    pass
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_dice = float(ckpt.get("best_val_dice", best_val_dice))
        else:
            model.load_state_dict(ckpt)
        print(f"[info] resumed from {rp} at epoch {start_epoch}, best_val_dice={best_val_dice:.4f}")

    accum_steps = max(1, int(args.accum_steps))
    max_grad_norm = float(args.max_grad_norm)

    t0 = time.time()

    for epoch in range(start_epoch, int(args.epochs) + 1):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for i, batch in enumerate(pbar, start=1):
            img = batch["image"].to(device)
            lab = batch["label"].to(device)

            if not torch.isfinite(img).all():
                img = torch.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
            if not torch.isfinite(lab).all():
                lab = torch.nan_to_num(lab, nan=0.0, posinf=1.0, neginf=0.0)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(img)
                loss = loss_fn(logits, lab) / accum_steps

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (i % accum_steps) == 0:
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            loss_item = float(loss.item()) * accum_steps
            epoch_loss += loss_item
            pbar.set_postfix(loss=loss_item)

        scheduler.step()
        avg_loss = epoch_loss / max(1, len(train_loader))

        if writer is not None:
            writer.add_scalar("train/loss", avg_loss, epoch)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], epoch)

        ckpt_payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if use_amp else None,
            "best_val_dice": best_val_dice,
            "args": vars(args),
        }

        save_every = int(getattr(args, "save_every", 5))
        if save_every <= 0:
            save_every = 1
        if (epoch % save_every == 0) or (epoch == int(args.epochs)):
            save_checkpoint(last_path, ckpt_payload)
            # Also save a numbered snapshot so you can roll back easily.
            save_checkpoint(ckpt_dir / f"epoch_{epoch:04d}.pt", ckpt_payload)


        if val_loader is not None and (epoch % int(args.val_every) == 0):
            metrics = evaluate(model, val_loader, device=device, roi=roi, overlap=float(args.overlap), use_amp=use_amp)
            val_dice = metrics["dice"]

            if writer is not None:
                writer.add_scalar("val/dice", val_dice, epoch)
                writer.add_scalar("val/precision", metrics["precision"], epoch)
                writer.add_scalar("val/recall", metrics["recall"], epoch)
            if "hd95_mm" in metrics and writer is not None:
                writer.add_scalar("val/hd95_mm", metrics["hd95_mm"], epoch)

            msg = f"[epoch {epoch}] train_loss={avg_loss:.4f} val_dice={val_dice:.4f} val_prec={metrics['precision']:.4f} val_rec={metrics['recall']:.4f}"
            if "hd95_mm" in metrics:
                msg += f" val_hd95={metrics['hd95_mm']:.2f}mm"
            print(msg)

            if val_dice > best_val_dice:
                best_val_dice = val_dice
                save_checkpoint(
                    best_path,
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict() if use_amp else None,
                        "best_val_dice": best_val_dice,
                        "args": vars(args),
                    },
                )
                print(f"  ✅ new best saved: {best_path} (dice={best_val_dice:.4f})")
        else:
            print(f"[epoch {epoch}] train_loss={avg_loss:.4f} (no val)")

    if writer is not None:
        writer.flush()
        writer.close()

    elapsed = time.time() - t0
    print(f"[done] finished in {elapsed/3600:.2f} hours")
    print(f"[done] best checkpoint: {best_path if best_path.exists() else '(none)'}")
    print(f"[done] last checkpoint: {last_path}")

    if args.test_at_end and test_loader is not None and best_path.exists():
        print("[test] evaluating test set using best checkpoint...")
        ckpt = torch.load(str(best_path), map_location="cpu")
        model.load_state_dict(ckpt["model"])
        model.to(device)
        metrics = evaluate(model, test_loader, device=device, roi=roi, overlap=float(args.overlap), use_amp=use_amp)
        print(f"[test] dice={metrics['dice']:.4f} precision={metrics['precision']:.4f} recall={metrics['recall']:.4f}" + (f" hd95={metrics.get('hd95_mm', float('nan')):.2f}mm" if "hd95_mm" in metrics else ""))
        (outdir / "test_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
