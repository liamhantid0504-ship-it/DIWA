"""
DIWA — Optimized 3D training & validation script (MONAI / PyTorch)
Aneurysm (intracranial) segmentation + optional vessel segmentation + quantitative (image-based) risk summary.

What this script does
- Trains a 3D segmentation model (default: SegResNet) for aneurysm masks.
- Optionally learns vessel segmentation if vessel labels exist (or exports a vesselness-based proxy).
- Runs validation periodically (Dice per channel) with fast sliding-window inference.
- Exports overlays + mask volumes for validation cases and writes a CSV risk report.

Important medical disclaimer
- This is research software. It is NOT a clinical device and must NOT be used for clinical diagnosis or treatment decisions.
- The included "risk assessment" is a simple imaging-derived heuristic summary (size/volume/probability) and is not a validated
  clinical rupture-risk model.

Expected data layout

Option A — flat folders (default)
  data_root/
    images/   (CTA/MRA volumes: .nii/.nii.gz or .npy)
    labels/   (aneurysm masks: same name or *_mask; binary mask or multi-class)
    vessels/  (optional vessel masks: same naming rules; binary mask)
    tensors/  (optional extra inputs as .pt tensors, aligned to image)

Option B — per-patient folders (your layout)
  data_root/
    Patient0001/
      Img/
      Mask/ or Masks/     (omit Mask(s) to treat as control)
      Augmented1/
        Img/
        Mask/ or Masks/
Mask conventions
- If aneurysm label is multi-class (values >1), we assume:
    0=background, 1=vessel, 2=aneurysm
  and will derive vessel/aneurysm channels automatically.
- If labels are binary (0/1), they are treated as aneurysm masks.

Usage (example)
  python AI_CODE_optimized_v3_aneurysm_vessel_risk.py --data_root /path/to/data --auto_tune --model segresnet

"""

from __future__ import annotations

import os
import glob
import re
import math
import json
import time
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

# MONAI
from monai.data import Dataset, CacheDataset
from monai.data.utils import list_data_collate
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.losses import DiceFocalLoss
from monai.transforms import (
    Identityd,
    Compose,
    EnsureTyped,
    MapTransform,
    RandCropByPosNegLabeld,
    RandSpatialCropSamplesd,
    RandFlipd,
    RandAffined,
    RandGaussianNoised,
    RandAdjustContrastd,
    RandShiftIntensityd,
    ScaleIntensityRangePercentilesd,
)

from monai.networks.nets import UNet, SegResNet

# Optional: SwinUNETR (heavier; may require more VRAM)
try:
    from monai.networks.nets import SwinUNETR  # type: ignore
    _HAS_SWIN = True
except Exception:
    SwinUNETR = None  # type: ignore
    _HAS_SWIN = False


# -------------------------
# Config
# -------------------------

@dataclass
class Config:
    # Data
    data_root: str
    images_dirname: str = "images"
    aneurysm_labels_dirname: str = "labels"
    vessels_dirname: str = "vessels"     # optional vessel labels folder
    tensors_dirname: str = "tensors"     # optional extra tensor input folder

    # Optional vessel-as-input folder (produced by a separate vessel model; must align to image)
    vessel_input_dirname: str = "vessel_prob"
    use_vessel_input: bool = False
    missing_vessel_input: str = "error"   # error | skip | zero

    modality: str = "ct"                 # "ct" or "mri" (for intensity normalization presets)

    # Split
    seed: int = 42
    val_fraction: float = 0.15

    # Case-level sampling balance (to handle many more controls than positives)
    pos_fraction: float = 0.50          # desired fraction of sampled cases that are positives (has label)
    max_pos_weight: float = 20.0        # clamp oversampling weight for stability

    # Patch sampling
    patch_size: Tuple[int, int, int] = (96, 96, 96)
    batch_size: int = 1
    num_samples_per_volume: int = 2      # crops per volume per iteration (effective batch increases)
    pos_neg_ratio: Tuple[int, int] = (2, 1)  # (pos, neg) for RandCropByPosNegLabeld

    # Model
    model: str = "segresnet"             # "segresnet" | "unet" | "swinunetr"
    base_channels: int = 32              # raise for bigger GPUs, lower for smaller
    out_channels: int = 2                # ch0=vessel, ch1=aneurysm (aneurysm-only uses ch1 anyway)

    # Training
    max_epochs: int = 300
    lr: float = 2e-4
    weight_decay: float = 1e-5
    grad_accum_steps: int = 1            # >1 for effective bigger batch without VRAM increase
    clip_grad_norm: float = 12.0

    # Loss weighting
    vessel_loss_weight: float = 0.0     # vessel is auxiliary; aneurysm is primary
    aneurysm_focal_gamma: float = 2.5
    vessel_focal_gamma: float = 1.5

    # Performance
    num_workers: int = 6
    persistent_workers: bool = True
    prefetch_factor: int = 2
    cache_rate: float = 0.2              # 0 disables caching; 0.2–1.0 speeds up IO heavy datasets
    pin_memory: bool = False           # page-lock CPU memory for faster H2D copies (can be unstable on some Windows setups)

    # AMP/compute
    use_amp: bool = True
    allow_tf32: bool = True
    compile_model: bool = False

    # Validation / inference
    validate_every: int = 5
    sw_batch_size: int = 2
    overlap: float = 0.25
    sw_mode: str = "constant"            # "constant" is faster than "gaussian"

    # Outputs
    out_dir: str = "./runs"
    save_every: int = 5
    keep_last: int = 3
    export_val_outputs: bool = True      # save masks/overlays for val set (end of training + best epochs)
    export_max_cases: int = 12           # cap exported val cases per export step (speed)
    default_spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0)  # for .npy volumes

    # Resume
    resume: bool = True                  # auto-resume from out_dir/last.pth if present
    resume_path: str = ""               # optional explicit weights/checkpoint path to load
    resume_epoch: int = -1              # if resume_path is weights-only, last completed epoch (so training starts at resume_epoch+1)


# -------------------------
# Runtime tuning / speed knobs
# -------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _auto_tune_workers_threads() -> Tuple[int, int]:
    """
    Heuristic: pushing workers/threads blindly can slow you down due to oversubscription.
    This returns a "high but safe" (num_workers, torch_threads) guess for most desktops.
    """
    cpu = os.cpu_count() or 8
    # workers: typically best around 1/2 to 3/4 of logical cores, capped
    num_workers = int(min(max(2, cpu // 2), 16))
    # torch intra-op threads: keep some headroom for DataLoader workers
    torch_threads = int(min(max(4, cpu // 2), 16))
    return num_workers, torch_threads


def configure_torch_for_speed(cfg: Config, device: torch.device, auto_tune: bool = False) -> None:
    # cuDNN autotuner (fastest for fixed patch sizes)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    if cfg.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    if auto_tune:
        nw, nt = _auto_tune_workers_threads()
        cfg.num_workers = int(max(cfg.num_workers, nw))
        try:
            torch.set_num_threads(nt)
        except Exception:
            pass

        # Set common BLAS thread env vars if user hasn't set them.
        os.environ.setdefault("OMP_NUM_THREADS", str(nt))
        os.environ.setdefault("MKL_NUM_THREADS", str(nt))

    # Prevent pathological oversubscription when user manually sets huge num_workers
    if cfg.num_workers > 0:
        try:
            # Let each worker have a small threadpool; main thread uses torch.set_num_threads
            os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "8"))
            os.environ.setdefault("MKL_NUM_THREADS", os.environ.get("MKL_NUM_THREADS", "8"))
        except Exception:
            pass

    if device.type == "cuda":
        try:
            torch.cuda.set_per_process_memory_fraction(1.0)
        except Exception:
            pass


# -------------------------
# IO helpers
# -------------------------

def _strip_known_ext(filename: str) -> str:
    if filename.lower().endswith(".nii.gz"):
        return filename[:-7]
    return os.path.splitext(filename)[0]


def _infer_channel_dim(arr: Union[np.ndarray, torch.Tensor]) -> Union[int, str]:
    if arr.ndim == 3:
        return "no_channel"
    if arr.ndim == 4:
        # Heuristic: small first/last dim is likely channel
        if arr.shape[0] <= 8 and arr.shape[1] > 8 and arr.shape[2] > 8 and arr.shape[3] > 8:
            return 0
        if arr.shape[-1] <= 8 and arr.shape[0] > 8 and arr.shape[1] > 8 and arr.shape[2] > 8:
            return -1
        return 0
    raise ValueError(f"Unsupported array ndim={arr.ndim}. Expected 3D or 4D.")


def _is_control_case(name: str) -> bool:
    return "control" in name.lower()


def _is_valid_npy(path: str) -> bool:
    try:
        arr = np.load(path, mmap_mode="r")
        return arr.size > 0
    except Exception:
        return False


def _load_array_with_meta(path: str):
    lower = path.lower()
    if lower.endswith(".npy"):
        arr = np.load(path)
        if arr.size == 0:
            raise ValueError(f"Empty array in {path}")
        meta = {"filename_or_obj": path}
        return arr, meta

    if lower.endswith(".nii") or lower.endswith(".nii.gz"):
        try:
            import nibabel as nib
        except Exception as exc:
            raise ImportError("Reading NIfTI files requires nibabel. Please install it.") from exc
        img = nib.load(path)
        arr = np.asanyarray(img.dataobj)
        meta = {
            "filename_or_obj": path,
            "affine": img.affine,
            "spacing": tuple(float(x) for x in img.header.get_zooms()[:3]),
        }
        return arr, meta

    if lower.endswith(".pt"):
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, dict):
            obj = obj.get("tensor", obj.get("data", obj))
        if not isinstance(obj, (torch.Tensor, np.ndarray)):
            raise TypeError(f"Unsupported .pt contents for {path}. Expected Tensor or ndarray.")
        meta = {"filename_or_obj": path}
        return obj, meta

    raise ValueError(f"Unsupported file type: {path}")


def _infer_label_path(img_path: str, labels_dir: str) -> Optional[str]:
    """
    Tries a few naming conventions:
      - exact same filename in labels_dir
      - swap _img -> _mask
    """
    name = os.path.basename(img_path)
    candidates = []

    if labels_dir and os.path.isdir(labels_dir):
        candidates.append(os.path.join(labels_dir, name))
        if "_img" in name:
            candidates.append(os.path.join(labels_dir, name.replace("_img", "_mask")))
        if "_image" in name:
            candidates.append(os.path.join(labels_dir, name.replace("_image", "_mask")))

    # also allow same folder
    candidates.append(os.path.join(os.path.dirname(img_path), name))
    if "_img" in name:
        candidates.append(os.path.join(os.path.dirname(img_path), name.replace("_img", "_mask")))

    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def _infer_vessel_label_path(img_path: str, vessels_dir: str) -> Optional[str]:
    """
    Vessels folder is optional. We try:
      - same filename
      - swap _img -> _vessel or _vesselmask / _vessels
      - swap _img -> _mask then append _vessel (common conventions)
    """
    if not vessels_dir or not os.path.isdir(vessels_dir):
        return None


def _infer_vessel_input_path(img_path: str, vessel_input_dir: str) -> Optional[str]:
    """
    Try to find a precomputed vessel probability / vessel map file aligned to img_path.
    Intended to use outputs from a separate vessel model as an *input channel* for aneurysm training.

    Recommended: store the vessel input with the SAME basename as the image inside vessel_input_dir.
      images/Patient0001.nii.gz  -> vessel_prob/Patient0001.nii.gz

    We also try a few suffix patterns for convenience.
    """
    if not vessel_input_dir or not os.path.isdir(vessel_input_dir):
        return None

    name = os.path.basename(img_path)
    base = _strip_known_ext(name)

    cands = [
        os.path.join(vessel_input_dir, name),
        os.path.join(vessel_input_dir, base + "_vesselprob.nii.gz"),
        os.path.join(vessel_input_dir, base + "_vesselprob.nii"),
        os.path.join(vessel_input_dir, base + "_vesselprob.npy"),
        os.path.join(vessel_input_dir, base + "_vessel_prob.nii.gz"),
        os.path.join(vessel_input_dir, base + "_vessel_prob.nii"),
        os.path.join(vessel_input_dir, base + "_vessel_prob.npy"),
        os.path.join(vessel_input_dir, base + "_vessel_pred.nii.gz"),
        os.path.join(vessel_input_dir, base + "_vessel_pred.nii"),
        os.path.join(vessel_input_dir, base + "_vessel_pred.npy"),
    ]
    lower = name.lower()
    if "_img" in lower:
        cands += [
            os.path.join(vessel_input_dir, name.replace("_img", "_vesselprob")),
            os.path.join(vessel_input_dir, name.replace("_img", "_vessel_prob")),
            os.path.join(vessel_input_dir, name.replace("_img", "_vessel_pred")),
        ]

    for c in cands:
        if os.path.exists(c):
            return c
        for ext in (".nii.gz", ".nii", ".npy", ".pt"):
            if os.path.exists(c + ext):
                return c + ext
    return None


def _attach_vessel_input_paths(
    cases: List[Dict[str, Optional[str]]],
    data_root: str,
    layout: str,
    vessel_input_dirname: str,
    missing_vessel_input: str,
) -> List[Dict[str, Optional[str]]]:
    """
    Adds case["vessel_in"] paths when available.
    missing_vessel_input:
      - error: raise if any case lacks vessel input
      - skip:  drop those cases
      - zero:  keep case; transforms will create a zero vessel_in channel
    """
    missing_vessel_input = (missing_vessel_input or "error").lower().strip()
    if missing_vessel_input not in ("error", "skip", "zero"):
        raise ValueError("missing_vessel_input must be one of: error, skip, zero")

    # Flat layout: a global folder under data_root.
    flat_dir = os.path.join(data_root, vessel_input_dirname) if vessel_input_dirname else ""
    flat_ok = os.path.isdir(flat_dir)

    out: List[Dict[str, Optional[str]]] = []
    missing = 0

    for c in cases:
        img = c.get("image")
        if not img:
            continue

        vin = None

        if layout == "flat" and flat_ok:
            vin = _infer_vessel_input_path(img, flat_dir)
        else:
            # Patient layout (or flat without vessel folder):
            # Try: same folder as image, patient root + vessel_input_dirname, plus a few common names.
            img_dir = os.path.dirname(img)
            parent = os.path.dirname(img_dir)
            # if the image lives in an Img/Images folder, patient root is its parent
            patient_root = parent if os.path.basename(img_dir).lower() in ("img", "images") else img_dir

            candidate_dirs = [img_dir]
            if vessel_input_dirname:
                candidate_dirs.append(os.path.join(patient_root, vessel_input_dirname))
            candidate_dirs += [
                os.path.join(patient_root, "vessel_prob"),
                os.path.join(patient_root, "vesselprob"),
                os.path.join(patient_root, "vessel_pred"),
                os.path.join(patient_root, "vesselin"),
                os.path.join(patient_root, "vessel_input"),
            ]

            for d in candidate_dirs:
                vin = _infer_vessel_input_path(img, d)
                if vin is not None:
                    break

        c = dict(c)
        c["vessel_in"] = vin

        if vin is None:
            missing += 1
            if missing_vessel_input == "error":
                raise FileNotFoundError(
                    f"Missing vessel input for image: {img}. "
                    f"Expected it in {flat_dir if flat_ok else 'a patient folder'} "
                    f"(name should match the image basename)."
                )
            if missing_vessel_input == "skip":
                continue
            # zero: keep; later we will generate a zero channel

        out.append(c)

    if vessel_input_dirname:
        print(f"[vessel_in] enabled folder='{vessel_input_dirname}' | missing={missing}/{len(cases)} policy={missing_vessel_input}")
    return out
    name = os.path.basename(img_path)
    base = _strip_known_ext(name)
    cands = [
        os.path.join(vessels_dir, name),
        os.path.join(vessels_dir, base + "_vessel.nii.gz"),
        os.path.join(vessels_dir, base + "_vessel.nii"),
        os.path.join(vessels_dir, base + "_vessel.npy"),
        os.path.join(vessels_dir, base + "_vessels.npy"),
        os.path.join(vessels_dir, base + "_vesselmask.npy"),
    ]
    if "_img" in name:
        cands += [
            os.path.join(vessels_dir, name.replace("_img", "_vessel")),
            os.path.join(vessels_dir, name.replace("_img", "_vessels")),
            os.path.join(vessels_dir, name.replace("_img", "_vesselmask")),
            os.path.join(vessels_dir, name.replace("_img", "_mask").replace("_mask", "_vesselmask")),
        ]

    for c in cands:
        if os.path.exists(c):
            return c
        # also try adding extensions if user stored without them
        for ext in (".nii.gz", ".nii", ".npy"):
            if os.path.exists(c + ext):
                return c + ext
    return None


def _find_images(root: str, recursive: bool) -> List[str]:
    if recursive:
        npys = glob.glob(os.path.join(root, "**", "*.npy"), recursive=True)
        npys = [p for p in npys if "_img" in os.path.basename(p).lower() or "_image" in os.path.basename(p).lower()]
        niis = glob.glob(os.path.join(root, "**", "*.nii"), recursive=True)
        niis += glob.glob(os.path.join(root, "**", "*.nii.gz"), recursive=True)
        # exclude obvious masks
        niis = [p for p in niis if "_mask" not in os.path.basename(p).lower() and "_label" not in os.path.basename(p).lower()]
        return sorted(npys + niis)

    return sorted(
        glob.glob(os.path.join(root, "*.nii"))
        + glob.glob(os.path.join(root, "*.nii.gz"))
        + glob.glob(os.path.join(root, "*.npy"))
    )



# -------------------------
# Patient-folder layout discovery (per-patient + augmented subfolders)
# -------------------------

SUPPORTED_EXTS = (".nii.gz", ".nii", ".npy")


def _list_volume_files(folder: str) -> List[str]:
    """List supported volume files inside a folder (non-recursive)."""
    if not folder or not os.path.isdir(folder):
        return []
    files: List[str] = []
    for ext in SUPPORTED_EXTS:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
    return sorted([f for f in files if os.path.isfile(f)])


def _list_image_files(folder: str) -> List[str]:
    """List likely image volume files inside a folder (non-recursive).

    For .npy we prefer filenames containing '_img' or '_image'.
    For .nii/.nii.gz we exclude obvious label names (mask/label/seg).
    If no clear image candidates exist and there are .npy files, we fall back to the largest .npy.
    """
    vols = _list_volume_files(folder)
    if not vols:
        return []
    imgs: List[str] = []
    npy_ambiguous: List[str] = []
    for f in vols:
        bn = os.path.basename(f).lower()
        if f.lower().endswith(".npy"):
            if ("_img" in bn) or ("_image" in bn) or bn.startswith("img") or bn.endswith("img.npy"):
                imgs.append(f)
            elif any(k in bn for k in ("mask", "label", "seg")):
                continue
            else:
                npy_ambiguous.append(f)
        else:
            # nii/nii.gz
            if any(k in bn for k in ("mask", "label", "seg")):
                continue
            imgs.append(f)
    if imgs:
        return sorted(imgs)

    # Fallback: pick the largest npy as the image (common when only two files exist: img + mask)
    if npy_ambiguous:
        try:
            npy_ambiguous = [p for p in npy_ambiguous if os.path.isfile(p)]
            npy_ambiguous.sort(key=lambda p: os.path.getsize(p), reverse=True)
            return [npy_ambiguous[0]]
        except Exception:
            return sorted(npy_ambiguous)
    return []

def _find_child_dir(parent: str, names: Tuple[str, ...]) -> Optional[str]:
    """Find a child directory by case-insensitive name match from a list of candidates."""
    if not parent or not os.path.isdir(parent):
        return None
    try:
        kids = [d for d in os.listdir(parent) if os.path.isdir(os.path.join(parent, d))]
    except Exception:
        return None
    lower_map = {d.lower(): d for d in kids}
    for n in names:
        d = lower_map.get(n.lower())
        if d:
            return os.path.join(parent, d)
    return None


def _match_corresponding_file(img_path: str, label_dir: str) -> Optional[str]:
    """Try to find the corresponding mask file for an image within label_dir."""
    if not label_dir or not os.path.isdir(label_dir):
        return None

    name = os.path.basename(img_path)
    base = _strip_known_ext(name)

    # 1) Same filename
    cands = [
        os.path.join(label_dir, name),
        os.path.join(label_dir, base + ".nii.gz"),
        os.path.join(label_dir, base + ".nii"),
        os.path.join(label_dir, base + ".npy"),
    ]

    # 2) Common rename patterns (img -> mask)
    lower = name.lower()
    repl_names: List[str] = []
    if "_img" in lower:
        repl_names.extend([
            re.sub(r"_img", "_mask", name, flags=re.IGNORECASE),
            re.sub(r"_img", "_seg", name, flags=re.IGNORECASE),
        ])
    if "img" in lower:
        repl_names.append(re.sub(r"img", "mask", name, flags=re.IGNORECASE))

    for rn in repl_names:
        rb = _strip_known_ext(rn)
        cands.extend([
            os.path.join(label_dir, rn),
            os.path.join(label_dir, rb + ".nii.gz"),
            os.path.join(label_dir, rb + ".nii"),
            os.path.join(label_dir, rb + ".npy"),
        ])

    for c in cands:
        if not c:
            continue
        # Avoid accidentally returning the image file itself when labels live in the same folder
        if os.path.abspath(c) == os.path.abspath(img_path):
            continue
        if os.path.exists(c):
            return c

    # 3) Fallback: if mask dir contains exactly one supported file, assume it's the match.
    label_files = _list_volume_files(label_dir)
    if len(label_files) == 1:
        return label_files[0]

    return None



def _looks_like_patient_layout(data_root: str) -> bool:
    """Heuristic to detect PatientXXXX/Img layouts quickly."""
    try:
        top = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
    except Exception:
        return False
    # check up to a few entries for speed
    for d in top[:200]:
        p = os.path.join(data_root, d)
        # direct Img folder
        if os.path.isdir(os.path.join(p, "Img")) or os.path.isdir(os.path.join(p, "img")):
            return True
        # one-level augmented: */*/Img
        try:
            subs = [sd for sd in os.listdir(p) if os.path.isdir(os.path.join(p, sd))]
        except Exception:
            continue
        for sd in subs[:50]:
            q = os.path.join(p, sd)
            if os.path.isdir(os.path.join(q, "Img")) or os.path.isdir(os.path.join(q, "img")):
                return True

        # variant folders with direct .npy (original/aug_01/aug_02/aug_03)
        for sd in subs[:50]:
            q = os.path.join(p, sd)
            if os.path.isdir(q):
                # look for *_img.npy directly inside q
                try:
                    for fn in os.listdir(q)[:200]:
                        lfn = fn.lower()
                        if lfn.endswith(".npy") and ("_img" in lfn or "_image" in lfn):
                            return True
                except Exception:
                    pass
    return False

def list_cases_patient_layout(
    data_root: str,
    tensors_dir: str,
    missing_mask: str = "empty",
    img_dir_names: Tuple[str, ...] = ("img",),
    mask_dir_names: Tuple[str, ...] = ("mask", "masks"),
    vessel_dir_names: Tuple[str, ...] = ("vessel", "vessels"),
) -> List[Dict[str, Optional[str]]]:
    """
    Discover cases in a per-patient structure such as:

      Patient0001/
        Img/
        Mask/
        Augmented1/
          Img/
          Masks/

    Controls may omit Mask/Masks. missing_mask controls behavior:
      - error: raise if a mask is missing
      - skip:  skip those images
      - empty: treat as control (all-zero targets via transforms)

    Returns dicts with keys: image, label, vessel, group, case_id (+ optional tensor).
    Group is the top-level folder under data_root (e.g., Patient0001) so we can split by patient.
    """
    if missing_mask not in ("error", "skip", "empty"):
        raise ValueError("missing_mask must be one of: error, skip, empty")

    cases: List[Dict[str, Optional[str]]] = []
    skipped = 0

    # Walk data_root; any directory that has an Img folder OR contains image files directly is treated as a "sample root".
    for root, dirs, _files in os.walk(data_root):
        dmap = {d.lower(): d for d in dirs}

        # Case A: explicit Img/ (classic patient layout)
        img_dir = None
        img_child = None
        for n in img_dir_names:
            if n.lower() in dmap:
                img_child = dmap[n.lower()]
                break
        if img_child is not None:
            img_dir = os.path.join(root, img_child)
            sample_root = root
        else:
            # Case B: direct files inside this folder (e.g., original/aug_01 containing *_img.npy + *_mask.npy)
            img_candidates = _list_image_files(root)
            if not img_candidates:
                continue
            img_dir = root
            sample_root = root

        mask_dir = _find_child_dir(sample_root, mask_dir_names)
        vessel_dir = _find_child_dir(sample_root, vessel_dir_names)

        # If no mask folder exists, many pipelines place *_mask.npy alongside the image.
        # We'll allow that by searching in the same folder as the image.
        mask_search_dir = mask_dir if mask_dir else sample_root
        vessel_search_dir = vessel_dir if vessel_dir else None

        imgs = _list_image_files(img_dir)
        if not imgs:
            continue

        # Group by patient/control folder name (prevents train/val leakage between augmented variants).
        rel_root = os.path.relpath(sample_root, data_root)
        parts = [p for p in rel_root.split(os.sep) if p and p != os.curdir]
        group = None
        for p in parts:
            lp = p.lower()
            if lp.startswith("patient") or lp.startswith("control"):
                group = p
                break
        if group is None:
            # fallback: first component
            group = parts[0] if parts else os.path.basename(sample_root)

        for img in imgs:
            if img.lower().endswith(".npy") and not _is_valid_npy(img):
                print(f"Skipping invalid image file (corrupt/empty): {img}")
                skipped += 1
                continue

            lbl = _match_corresponding_file(img, mask_search_dir) if mask_search_dir else None
            vessel_lbl = _match_corresponding_file(img, vessel_search_dir) if vessel_search_dir else None

            if lbl is None:
                if missing_mask == "error":
                    raise FileNotFoundError(f"Missing mask for image: {img} (expected near {mask_dir or sample_root})")
                if missing_mask == "skip":
                    skipped += 1
                    continue
            else:
                if lbl.lower().endswith(".npy") and not _is_valid_npy(lbl):
                    print(f"Skipping invalid mask file (corrupt/empty): {lbl}")
                    skipped += 1
                    continue

            case: Dict[str, Optional[str]] = {
                "image": img,
                "label": lbl,
                "vessel": vessel_lbl,
                "group": group,
            }

            # Unique ID from relative path (prevents collisions between augmented copies)
            rel_img = os.path.relpath(img, data_root)
            case["case_id"] = _strip_known_ext(rel_img).replace(os.sep, "__")

            # Optional tensor (rare for patient layout)
            if tensors_dir and os.path.isdir(tensors_dir):
                tensor_name = _strip_known_ext(os.path.basename(img)) + ".pt"
                tensor_path = os.path.join(tensors_dir, tensor_name)
                if os.path.exists(tensor_path):
                    case["tensor"] = tensor_path

            cases.append(case)

    if not cases:
        raise FileNotFoundError(
            f"No cases found in patient layout under {data_root}. Expected folders like PatientXXXX/Img (and optional Mask/Masks) OR variant folders (original/aug_01/...) containing *_img.npy (+ *_mask.npy)."
        )

    if skipped:
        print(f"Skipped {skipped} files (invalid or missing_mask=skip).")

    missing = sum(1 for c in cases if c.get("label") is None)
    if missing and missing_mask == "empty":
        print(f"[info] {missing}/{len(cases)} images have no masks and will be treated as controls (all-zero targets).")

    return cases


def list_cases(images_dir: str, labels_dir: str, vessels_dir: str, tensors_dir: str, missing_mask: str = "error") -> List[Dict[str, Optional[str]]]:
    if missing_mask not in ("error", "skip", "empty"):
        raise ValueError("missing_mask must be one of: error, skip, empty")
    imgs = _find_images(images_dir, recursive=False)
    recursive_used = False
    search_roots = [images_dir]

    if not imgs:
        root = os.path.dirname(images_dir)
        if root and root != images_dir:
            imgs = _find_images(root, recursive=True)
            search_roots.append(root)
            recursive_used = True

    if not imgs:
        rec_note = " (recursive)" if recursive_used else ""
        raise FileNotFoundError(f"No images found in: {', '.join(search_roots)}{rec_note}")

    tensors = []
    if tensors_dir and os.path.isdir(tensors_dir):
        tensors = sorted(glob.glob(os.path.join(tensors_dir, "*.pt")))
    require_tensors = bool(tensors)

    cases: List[Dict[str, Optional[str]]] = []
    skipped = 0

    for img in imgs:
        name = os.path.basename(img)
        if img.lower().endswith(".npy") and not _is_valid_npy(img):
            print(f"Skipping invalid image file (corrupt/empty): {img}")
            skipped += 1
            continue

        lbl = _infer_label_path(img, labels_dir)
        if lbl is None:
            if missing_mask == "error" and not _is_control_case(name):
                raise FileNotFoundError(f"Missing aneurysm label for {name}. Looked in {labels_dir} and image folder.")
            if missing_mask == "skip":
                skipped += 1
                continue
            # missing_mask == "empty" (or control cases) will be treated as all-zero targets later.

        if lbl and lbl.lower().endswith(".npy") and not _is_valid_npy(lbl):
            if _is_control_case(name):
                print(f"Ignoring invalid label for control case: {lbl}")
                lbl = None
            else:
                print(f"Skipping invalid label file (corrupt/empty): {lbl}")
                skipped += 1
                continue

        vessel_lbl = _infer_vessel_label_path(img, vessels_dir)

        case: Dict[str, Optional[str]] = {"image": img, "label": lbl, "vessel": vessel_lbl}

        if tensors_dir and os.path.isdir(tensors_dir):
            tensor_name = _strip_known_ext(name) + ".pt"
            tensor_path = os.path.join(tensors_dir, tensor_name)
            if os.path.exists(tensor_path):
                case["tensor"] = tensor_path
            elif require_tensors:
                raise FileNotFoundError(f"Missing tensor for {name}. Expected: {tensor_path}")

        cases.append(case)

    if skipped:
        print(f"Skipped {skipped} invalid files.")

    return cases


def split_cases(cases: List[Dict[str, Optional[str]]], val_fraction: float, seed: int):
    rng = random.Random(seed)
    cases = cases[:]
    rng.shuffle(cases)
    n_val = max(1, int(round(len(cases) * val_fraction)))
    return cases[n_val:], cases[:n_val]



def split_cases_grouped(
    cases: List[Dict[str, Optional[str]]],
    val_fraction: float,
    seed: int,
    group_key: str = "group",
):
    """Split by patient/group to avoid augmentation leakage across train/val."""
    rng = random.Random(seed)
    groups: Dict[str, List[Dict[str, Optional[str]]]] = {}
    for c in cases:
        g = str(c.get(group_key) or "ungrouped")
        groups.setdefault(g, []).append(c)

    keys = list(groups.keys())
    rng.shuffle(keys)
    n_val_groups = max(1, int(round(len(keys) * val_fraction)))
    val_groups = set(keys[:n_val_groups])

    train, val = [], []
    for g, items in groups.items():
        (val if g in val_groups else train).extend(items)

    return train, val


def infer_tensor_channels(first_tensor_path: str) -> int:
    obj = torch.load(first_tensor_path, map_location="cpu")
    if isinstance(obj, dict):
        obj = obj.get("tensor", obj.get("data", obj))
    if isinstance(obj, np.ndarray):
        ch_dim = _infer_channel_dim(obj)
        return 1 if ch_dim == "no_channel" else (obj.shape[0] if ch_dim == 0 else obj.shape[-1])
    if isinstance(obj, torch.Tensor):
        ch_dim = _infer_channel_dim(obj)
        return 1 if ch_dim == "no_channel" else (obj.shape[0] if ch_dim == 0 else obj.shape[-1])
    raise TypeError(f"Unsupported tensor type in {first_tensor_path}: {type(obj)}")


# -------------------------
# MONAI-style transforms
# -------------------------

class LoadNpyOrNiftiTensord(MapTransform):
    def __init__(self, keys, allow_missing_keys: bool = False):
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            val = d.get(key)
            if val is None:
                continue
            if isinstance(val, (np.ndarray, torch.Tensor)):
                continue
            if not isinstance(val, (str, os.PathLike)):
                raise TypeError(f"Expected path-like for key '{key}', got {type(val)}")
            arr, meta = _load_array_with_meta(os.fspath(val))
            d[key] = arr
            d[f"{key}_meta"] = meta
        return d


class EnsureChannelFirstSmartd(MapTransform):
    def __init__(self, keys, allow_missing_keys: bool = False):
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            arr = d.get(key)
            if arr is None:
                continue
            ch_dim = _infer_channel_dim(arr)
            if isinstance(arr, torch.Tensor):
                if ch_dim == "no_channel":
                    arr = arr.unsqueeze(0)
                elif ch_dim == -1:
                    arr = torch.movedim(arr, -1, 0)
            else:
                arr = np.asarray(arr)
                if ch_dim == "no_channel":
                    arr = arr[None, ...]
                elif ch_dim == -1:
                    arr = np.moveaxis(arr, -1, 0)
            d[key] = arr
        return d


class BuildTargetsFromLabeld(MapTransform):
    """
    Produces:
      aneurysm: (1,D,H,W)
      vessel:   (1,D,H,W)
      has_vessel_label: scalar float (0/1) used to gate vessel loss
    Supports:
      - binary aneurysm label (0/1)
      - multi-class label (0=bg,1=vessel,2=aneurysm)
      - optional separate vessel label file in key "vessel"
    """
    def __init__(self, label_key="label", vessel_key="vessel", allow_missing_keys: bool = False):
        super().__init__([label_key, vessel_key], allow_missing_keys)
        self.label_key = label_key
        self.vessel_key = vessel_key

    def __call__(self, data):
        d = dict(data)

        label = d.get(self.label_key)
        vessel_label = d.get(self.vessel_key)

        # If missing label for control, create zeros based on image shape later in EnsureLabelForControlD.
        if label is None:
            d["aneurysm"] = None
            d["vessel_gt"] = None
            d["has_vessel_label"] = 0.0
            # Drop raw label/vessel keys to avoid NoneType collate issues and reduce batch payload
            d.pop(self.label_key, None)
            d.pop(self.vessel_key, None)
            return d

        lab = np.asarray(label) if not isinstance(label, torch.Tensor) else label.detach().cpu().numpy()
        # lab may have channel dim already; collapse to first channel for parsing
        if lab.ndim == 4 and lab.shape[0] == 1:
            lab0 = lab[0]
        elif lab.ndim == 3:
            lab0 = lab
        else:
            # if multi-channel label already provided, treat ch0=vessel, ch1=aneurysm
            if lab.ndim == 4 and lab.shape[0] >= 2:
                vessel = (lab[0] > 0).astype(np.float32)
                aneurysm = (lab[1] > 0).astype(np.float32)
                d["aneurysm"] = aneurysm[None, ...]
                d["vessel_gt"] = vessel[None, ...]
                d["has_vessel_label"] = 1.0
                # Drop raw label/vessel keys to avoid NoneType collate issues and reduce batch payload
                d.pop(self.label_key, None)
                d.pop(self.vessel_key, None)
                return d
            raise ValueError(f"Unsupported label shape for parsing: {lab.shape}")

        uniq = np.unique(lab0)
        if uniq.max() > 1.0:
            # Assume 1=vessel, 2=aneurysm
            vessel = (lab0 == 1).astype(np.float32)
            aneurysm = (lab0 == 2).astype(np.float32)
            d["aneurysm"] = aneurysm[None, ...]
            d["vessel_gt"] = vessel[None, ...]
            d["has_vessel_label"] = 1.0
            # Drop raw label/vessel keys to avoid NoneType collate issues and reduce batch payload
            d.pop(self.label_key, None)
            d.pop(self.vessel_key, None)
            return d

        # Binary aneurysm label
        aneurysm = (lab0 > 0).astype(np.float32)
        d["aneurysm"] = aneurysm[None, ...]

        # Separate vessel label if provided
        if vessel_label is not None:
            v = np.asarray(vessel_label) if not isinstance(vessel_label, torch.Tensor) else vessel_label.detach().cpu().numpy()
            if v.ndim == 4 and v.shape[0] == 1:
                v0 = v[0]
            elif v.ndim == 3:
                v0 = v
            else:
                raise ValueError(f"Unsupported vessel label shape: {v.shape}")
            vessel = (v0 > 0).astype(np.float32)
            d["vessel_gt"] = vessel[None, ...]
            d["has_vessel_label"] = 1.0
        else:
            d["vessel_gt"] = np.zeros_like(d["aneurysm"], dtype=np.float32)
            d["has_vessel_label"] = 0.0

        # Drop raw label/vessel keys to avoid NoneType collate issues and reduce batch payload
        d.pop(self.label_key, None)
        d.pop(self.vessel_key, None)
        return d

class EnsureLabelForControlD(MapTransform):
    """
    If aneurysm label is missing, create an all-zero aneurysm target (and vessel GT zeros).
    This supports "control" cases where you may not have a mask file.
    """
    def __init__(self, image_key: str = "image", allow_missing_keys: bool = False):
        super().__init__([image_key], allow_missing_keys)
        self.image_key = image_key

    def __call__(self, data):
        d = dict(data)
        if d.get("aneurysm") is None:
            img = d.get(self.image_key)
            if img is None:
                raise ValueError("Missing image while creating a zero label mask.")
            # img is expected channel-first by now
            if isinstance(img, torch.Tensor):
                shp = tuple(img.shape[1:])
            else:
                shp = tuple(np.asarray(img).shape[1:])
            d["aneurysm"] = np.zeros((1, *shp), dtype=np.float32)
            d["vessel_gt"] = np.zeros((1, *shp), dtype=np.float32)
            d["has_vessel_label"] = 0.0
        return d



class EnsureVesselInputForMissingD(MapTransform):
    """
    If cfg.use_vessel_input is enabled but some cases have no vessel_in file (missing_vessel_input='zero'),
    create a zero vessel_in volume matching the image shape so spatial transforms and patch sampling work.

    This runs after image is loaded.
    """
    def __init__(self, image_key: str = "image", vessel_in_key: str = "vessel_in", allow_missing_keys: bool = False):
        super().__init__([image_key, vessel_in_key], allow_missing_keys=allow_missing_keys)
        self.image_key = image_key
        self.vessel_in_key = vessel_in_key

    def __call__(self, data):
        d = dict(data)
        img = d.get(self.image_key)
        if img is None:
            return d
        vin = d.get(self.vessel_in_key)
        if vin is None:
            # img is expected to be (C,D,H,W) or (D,H,W)
            if isinstance(img, torch.Tensor):
                if img.ndim == 3:
                    d[self.vessel_in_key] = torch.zeros_like(img).unsqueeze(0)
                elif img.ndim == 4:
                    d[self.vessel_in_key] = torch.zeros((1, *img.shape[1:]), dtype=img.dtype)
                else:
                    raise ValueError(f"Unexpected image ndim for vessel_in fill: {img.ndim}")
            else:
                arr = np.asarray(img)
                if arr.ndim == 3:
                    d[self.vessel_in_key] = np.zeros((1, *arr.shape), dtype=np.float32)
                elif arr.ndim == 4:
                    d[self.vessel_in_key] = np.zeros((1, *arr.shape[1:]), dtype=np.float32)
                else:
                    raise ValueError(f"Unexpected image ndim for vessel_in fill: {arr.ndim}")
        return d


def infer_volume_channels(path: str) -> int:
    """Infer channel count for .npy/.nii/.nii.gz/.pt using _load_array_with_meta + _infer_channel_dim."""
    arr, _meta = _load_array_with_meta(path)
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu()
    arr = np.asarray(arr)
    ch_dim = _infer_channel_dim(arr)
    if ch_dim == "no_channel":
        return 1
    return int(arr.shape[0] if ch_dim == 0 else arr.shape[-1])

class SmartPatchSampled:
    """Patch sampler that uses positive/negative label sampling when foreground exists,
    otherwise falls back to random spatial crops (for controls / empty masks).

    This avoids MONAI warnings about 'Num foregrounds 0' and ensures controls still produce valid patches.
    """
    def __init__(self, img_keys, patch_size, num_samples, pos, neg):
        self.img_keys = list(img_keys)
        self.patch_size = tuple(patch_size)
        self.num_samples = int(num_samples)
        self.pos = int(pos)
        self.neg = int(neg)

        self._posneg = RandCropByPosNegLabeld(
            keys=self.img_keys + ["aneurysm", "vessel_gt"],
            label_key="aneurysm",
            spatial_size=self.patch_size,
            pos=self.pos,
            neg=self.neg,
            num_samples=self.num_samples,
            image_key="image",
            image_threshold=0,
        )
        self._rand = RandSpatialCropSamplesd(
            keys=self.img_keys + ["aneurysm", "vessel_gt"],
            roi_size=self.patch_size,
            num_samples=self.num_samples,
            random_size=False,
        )

    def __call__(self, data):
        d = dict(data)
        a = d.get("aneurysm", None)
        has_fg = False
        try:
            if a is None:
                has_fg = False
            elif isinstance(a, torch.Tensor):
                # a is (C,D,H,W)
                has_fg = bool(torch.any(a > 0).item())
            else:
                arr = np.asarray(a)
                has_fg = bool(np.any(arr > 0))
        except Exception:
            has_fg = False

        if has_fg:
            return self._posneg(d)
        return self._rand(d)

class DropMeta:
    """Remove *meta fields to keep DataLoader collation fast and deterministic."""
    def __call__(self, data):
        d = dict(data)
        for k in list(d.keys()):
            if str(k).endswith("_meta"):
                d.pop(k, None)
        return d


def build_transforms(cfg: Config, use_tensor: bool, use_vessel_input: bool):
    img_keys = ["image"]
    if use_tensor:
        img_keys.append("tensor")
    if use_vessel_input:
        img_keys.append("vessel_in")

    # Intensity normalization presets:
    # - Use percentile scaling for both CT/MRA to be robust to scanner differences.
    # (You can change percentiles for your dataset if needed.)
    norm = ScaleIntensityRangePercentilesd(
        keys=["image"],
        lower=0.5,
        upper=99.5,
        b_min=0.0,
        b_max=1.0,
        clip=True,
    )

    base = [
        LoadNpyOrNiftiTensord(keys=["image", "label", "vessel"] + (["tensor"] if use_tensor else []) + (["vessel_in"] if use_vessel_input else [])),
        EnsureChannelFirstSmartd(keys=["image"] + (["tensor"] if use_tensor else []) + (["vessel_in"] if use_vessel_input else []) + ["label", "vessel"]),
        BuildTargetsFromLabeld(label_key="label", vessel_key="vessel"),
        EnsureLabelForControlD(image_key="image"),
        (EnsureVesselInputForMissingD(image_key="image", vessel_in_key="vessel_in") if use_vessel_input else Identityd(keys=["image"])),
        norm,
        DropMeta(),
    ]

    # Data augmentation: mild but effective for 3D angiography.
    aug = [
        RandFlipd(keys=img_keys + ["aneurysm", "vessel_gt"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=img_keys + ["aneurysm", "vessel_gt"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=img_keys + ["aneurysm", "vessel_gt"], prob=0.5, spatial_axis=2),
        RandAffined(
            keys=img_keys + ["aneurysm", "vessel_gt"],
            prob=0.35,
            rotate_range=(math.radians(10), math.radians(10), math.radians(10)),
            shear_range=(0.02, 0.02, 0.02),
            scale_range=(0.08, 0.08, 0.08),
            translate_range=(6, 6, 6),
            mode=("bilinear",) * len(img_keys) + ("nearest", "nearest"),
            padding_mode="border",
        ),
        RandGaussianNoised(keys=img_keys, prob=0.20, mean=0.0, std=0.02),
        RandAdjustContrastd(keys=img_keys, prob=0.20, gamma=(0.7, 1.5)),
        RandShiftIntensityd(keys=img_keys, prob=0.20, offsets=0.10),
    ]

    train = Compose(
        base
        + [
            # Sample patches focusing on aneurysm positives to fight class imbalance
            SmartPatchSampled(img_keys=img_keys, patch_size=cfg.patch_size, num_samples=cfg.num_samples_per_volume, pos=cfg.pos_neg_ratio[0], neg=cfg.pos_neg_ratio[1]),
            EnsureTyped(keys=img_keys + ["aneurysm", "vessel_gt"], track_meta=False),
        ]
        + aug
    )

    val = Compose(base + [EnsureTyped(keys=img_keys + ["aneurysm", "vessel_gt"], track_meta=False)])
    return train, val


# -------------------------
# Model / loss
# -------------------------

def build_model(cfg: Config, device: torch.device, in_channels: int) -> torch.nn.Module:
    model_name = (cfg.model or "segresnet").lower()

    if model_name == "unet":
        model = UNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=cfg.out_channels,
            channels=(cfg.base_channels, cfg.base_channels * 2, cfg.base_channels * 4, cfg.base_channels * 8),
            strides=(2, 2, 2),
            num_res_units=2,
            norm="INSTANCE",
        )
    elif model_name == "swinunetr":
        if not _HAS_SWIN:
            raise RuntimeError("SwinUNETR not available in this MONAI install. Use --model segresnet or --model unet.")
        # SwinUNETR needs img_size to match patch size
        model = SwinUNETR(
            img_size=cfg.patch_size,
            in_channels=in_channels,
            out_channels=cfg.out_channels,
            feature_size=cfg.base_channels,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            dropout_path_rate=0.0,
            use_checkpoint=True,  # saves VRAM
        )
    else:
        # SegResNet is a strong default for 3D medical segmentation with good speed.
        model = SegResNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=cfg.out_channels,
            init_filters=cfg.base_channels,
            dropout_prob=0.0,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
        )

    model = model.to(device)

    if cfg.compile_model and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)  # type: ignore[attr-defined]
        except Exception as exc:
            print(f"[warn] torch.compile failed, continuing without compile: {exc}")

    return model


def _dice_focal_loss(sigmoid_pred: torch.Tensor, target: torch.Tensor, gamma: float) -> torch.Tensor:
    # DiceFocalLoss expects raw logits with sigmoid=True
    return DiceFocalLoss(sigmoid=True, gamma=gamma)(sigmoid_pred, target)


def pack_inputs(batch: Dict[str, torch.Tensor], device: torch.device, use_tensor: bool, use_vessel_input: bool, missing_vessel_input: str = "error") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
      x: (B, C, D,H,W)
      aneurysm: (B,1,D,H,W)
      vessel_gt: (B,1,D,H,W)
      has_vessel_label: (B,) float tensor 0/1
    """
    img = batch["image"].to(device, non_blocking=True)
    aneurysm = batch["aneurysm"].to(device, non_blocking=True)
    vessel_gt = batch["vessel_gt"].to(device, non_blocking=True)
    has_vessel = torch.as_tensor(batch.get("has_vessel_label", 0.0), device=device, dtype=torch.float32).view(-1)

    x = img

    if use_tensor:
        ten = batch.get("tensor")
        if ten is None:
            raise ValueError("use_tensor=True but batch has no 'tensor'.")
        ten = ten.to(device, non_blocking=True)
        if img.shape[0] != ten.shape[0] or img.shape[2:] != ten.shape[2:]:
            raise ValueError(f"Tensor input shape mismatch. image={tuple(img.shape)} tensor={tuple(ten.shape)}")
        x = torch.cat([x, ten], dim=1)

    if use_vessel_input:
        vin = batch.get("vessel_in")
        if vin is None:
            pol = (missing_vessel_input or "error").lower().strip()
            if pol == "error":
                raise ValueError("use_vessel_input=True but batch has no 'vessel_in'. Provide vessel maps or set --missing_vessel_input zero/skip.")
            # zero: create a zero channel matching the image
            vin = torch.zeros((img.shape[0], 1, *img.shape[2:]), device=device, dtype=img.dtype)
        else:
            vin = vin.to(device, non_blocking=True)
            # Ensure channel-first 1-channel shape
            if vin.ndim == 4:
                vin = vin.unsqueeze(1)
            if vin.shape[0] != img.shape[0] or vin.shape[2:] != img.shape[2:]:
                raise ValueError(f"Vessel input shape mismatch. image={tuple(img.shape)} vessel_in={tuple(vin.shape)}")
            # Normalize vessel input to [0,1] (probability-like)
            vin = vin.float()
            vin = torch.nan_to_num(vin, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        x = torch.cat([x, vin], dim=1)

    return x, aneurysm, vessel_gt, has_vessel


def compute_loss(cfg: Config, logits: torch.Tensor, aneurysm: torch.Tensor, vessel_gt: torch.Tensor, has_vessel: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    logits: (B,2,D,H,W) with channels:
      0=vessel, 1=aneurysm
    """
    if logits.shape[1] < 2:
        raise ValueError(f"Expected logits with 2 channels (vessel, aneurysm), got {tuple(logits.shape)}")

    vessel_logits = logits[:, 0:1]
    aneurysm_logits = logits[:, 1:2]

    aneurysm_loss = _dice_focal_loss(aneurysm_logits, aneurysm, gamma=cfg.aneurysm_focal_gamma)

    # Vessel loss: compute ONLY on items that actually have vessel labels.
    # This avoids NaN propagation when vessel_gt is all zeros and has_vessel==0.
    vessel_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
    vessel_gate = has_vessel.mean().clamp(0.0, 1.0)
    if cfg.vessel_loss_weight > 0 and float(vessel_gate.detach().item()) > 0.0:
        mask = (has_vessel > 0.5).view(-1, 1, 1, 1, 1)
        if mask.any():
            vessel_logits_l = vessel_logits[mask.expand_as(vessel_logits)].view(-1, 1, *vessel_logits.shape[2:])
            vessel_gt_l = vessel_gt[mask.expand_as(vessel_gt)].view(-1, 1, *vessel_gt.shape[2:])
            vessel_loss = _dice_focal_loss(vessel_logits_l, vessel_gt_l, gamma=cfg.vessel_focal_gamma)
        else:
            vessel_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)

    total = aneurysm_loss + cfg.vessel_loss_weight * vessel_loss

    stats = {
        "loss_total": float(total.detach().item()),
        "loss_aneurysm": float(aneurysm_loss.detach().item()),
        "loss_vessel": float(vessel_loss.detach().item()),
        "vessel_gate": float(vessel_gate.detach().item()),
    }
    return total, stats


# -------------------------
# Checkpointing
# -------------------------

def _load_state_dict_flexible_in_channels(model: torch.nn.Module, ckpt_state: Dict[str, torch.Tensor]) -> bool:
    """
    Load ckpt_state into model.
    If the only mismatch is extra input channels in the first conv/patch-embed layer (due to vessel_in / tensors),
    expand the checkpoint weights with zeros for the new channels so the model starts with the same behavior and can learn the new channel.
    Returns True if an adaptation was applied, else False.
    """
    model_sd = model.state_dict()
    adapted = False

    new_sd: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []

    for k, v in ckpt_state.items():
        if k not in model_sd:
            continue
        tv = model_sd[k]
        if not isinstance(v, torch.Tensor):
            try:
                v = torch.as_tensor(v)
            except Exception:
                continue

        if v.shape == tv.shape:
            new_sd[k] = v
            continue

        # Attempt in-channel expansion for conv-like weights:
        # expected shape: (out_channels, in_channels, kD, kH, kW) or (out, in, kH, kW) for some layers
        if v.ndim == tv.ndim and v.ndim in (4, 5) and v.shape[0] == tv.shape[0] and v.shape[2:] == tv.shape[2:]:
            old_in = v.shape[1]
            new_in = tv.shape[1]
            if new_in > old_in:
                expanded = torch.zeros(tv.shape, dtype=v.dtype)
                expanded[:, :old_in, ...] = v
                new_sd[k] = expanded
                adapted = True
                continue

        skipped.append(k)

    missing_keys, unexpected_keys = model.load_state_dict(new_sd, strict=False)
    if adapted:
        print(f"[resume] Adapted checkpoint for new input channels. Loaded={len(new_sd)} skipped_shape_mismatch={len(skipped)} missing={len(missing_keys)} unexpected={len(unexpected_keys)}")
    return adapted

def _rotate_checkpoints(out_dir: str, prefix: str, keep_last: int):
    if keep_last <= 0:
        return
    ckpts = sorted(glob.glob(os.path.join(out_dir, f"{prefix}_epoch_*.pth")))
    if len(ckpts) <= keep_last:
        return
    for p in ckpts[: max(0, len(ckpts) - keep_last)]:
        try:
            os.remove(p)
        except OSError:
            pass


def save_weights(out_dir: str, model: torch.nn.Module, epoch: int, prefix: str = "weights"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{prefix}_epoch_{epoch:04d}.pth")
    torch.save(model.state_dict(), path)
    return path


def save_checkpoint(
    out_dir: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler],
    epoch: int,
    best_score: float,
    cfg: Config,
    tag: str = "last",
):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{tag}.pth")
    payload = {
        "epoch": epoch,
        "best_score": best_score,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "cfg": cfg.__dict__,
    }
    if scaler is not None:
        payload["scaler_state"] = scaler.state_dict()
    torch.save(payload, path)
    return path


def try_resume(cfg: Config, model: torch.nn.Module, optimizer: torch.optim.Optimizer, scaler: Optional[torch.cuda.amp.GradScaler]) -> Tuple[int, float]:
    """
    Resume helper.

    Priority:
      1) If cfg.resume_path is set -> load that file (weights OR full checkpoint).
      2) Else if cfg.resume -> load out_dir/last.pth (full checkpoint).

    Returns (start_epoch, best_score).
    """
    # 1) Explicit resume path (rollback / manual resume)
    if getattr(cfg, "resume_path", ""):
        rp = str(cfg.resume_path)
        if os.path.exists(rp):
            print(f"[resume] Loading resume_path: {rp}")
            ckpt = torch.load(rp, map_location="cpu")
            # Two supported formats:
            #  - full checkpoint dict: {"model_state", "optimizer_state", "scaler_state", "epoch", "best_score", ...}
            #  - pure weights: model.state_dict()
            if isinstance(ckpt, dict) and "model_state" in ckpt:
                _adapted = _load_state_dict_flexible_in_channels(model, ckpt["model_state"]) or False
                # Only load optimizer/scaler if they exist AND the model param shapes match.
                # If we adapted input channels, optimizer state will not be compatible.
                if (not _adapted) and "optimizer_state" in ckpt:
                    try:
                        optimizer.load_state_dict(ckpt["optimizer_state"])
                    except Exception as exc:
                        print(f"[resume] (warn) Could not load optimizer_state: {exc}")
                if (not _adapted) and scaler is not None and "scaler_state" in ckpt:
                    try:
                        scaler.load_state_dict(ckpt["scaler_state"])
                    except Exception as exc:
                        print(f"[resume] (warn) Could not load scaler_state: {exc}")
                start_epoch = int(ckpt.get("epoch", 0))
                best_score = float(ckpt.get("best_score", -1.0))
                print(f"[resume] start_epoch={start_epoch} best_score={best_score:.4f}")
                return start_epoch, best_score
            else:
                # Assume it is a raw state_dict (weights-only checkpoint)
                try:
                    _load_state_dict_flexible_in_channels(model, ckpt)
                except Exception as exc:
                    raise RuntimeError(f"resume_path did not look like a model checkpoint or state_dict: {rp}") from exc
                # Weights-only resume: optimizer/scaler/epoch are not available.
                # Allow user to provide a manual epoch via --resume_epoch so training continues at that point.
                # weights-only resume: optimizer/scaler/epoch are not available.
                # We can still continue training from these weights.
                # Priority for start_epoch:
                #   1) explicit --resume_epoch (>=0)
                #   2) infer from filename like weights_epoch_0040.pth
                #   3) default 0
                start_epoch = 0
                user_epoch = None
                if hasattr(cfg, "resume_epoch") and cfg.resume_epoch is not None and int(cfg.resume_epoch) >= 0:
                    user_epoch = int(cfg.resume_epoch)

                inferred_epoch = None
                try:
                    base = os.path.basename(rp)
                    m = re.search(r"epoch[_-]?0*([0-9]+)", base, flags=re.IGNORECASE)
                    if m:
                        inferred_epoch = int(m.group(1))
                except Exception:
                    inferred_epoch = None

                if user_epoch is not None:
                    start_epoch = user_epoch
                elif inferred_epoch is not None:
                    start_epoch = inferred_epoch

                best_score = -1.0
                print(f"[resume] Loaded model weights only (no optimizer/scaler). resume_epoch_arg={user_epoch} inferred_epoch={inferred_epoch} -> start_epoch={start_epoch} best_score={best_score:.1f}")
                return start_epoch, best_score
        else:
            print(f"[resume] (warn) resume_path not found: {rp}. Continuing without resume.")

    # 2) Default auto-resume from last.pth
    ckpt_path = os.path.join(cfg.out_dir, "last.pth")
    if not cfg.resume or not os.path.exists(ckpt_path):
        return 0, -1.0

    print(f"[resume] Loading: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    if scaler is not None and "scaler_state" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state"])
    start_epoch = int(ckpt.get("epoch", 0))
    best_score = float(ckpt.get("best_score", -1.0))
    print(f"[resume] start_epoch={start_epoch} best_score={best_score:.4f}")
    return start_epoch, best_score



# -------------------------
# Validation / metrics
# -------------------------

@torch.inference_mode()
def validate(cfg: Config, model: torch.nn.Module, val_loader: DataLoader, device: torch.device, use_tensor: bool, use_vessel_input: bool) -> Dict[str, float]:
    model.eval()
    # Dice per channel
    dice = DiceMetric(include_background=False, reduction="mean_batch")

    # accumulators
    vessel_dices: List[float] = []
    aneurysm_dices: List[float] = []

    for batch in tqdm(val_loader, desc="Validating", leave=False):
        x, aneurysm, vessel_gt, _has_vessel = pack_inputs(batch, device, use_tensor, use_vessel_input, cfg.missing_vessel_input)

        logits = sliding_window_inference(
            x,
            roi_size=cfg.patch_size,
            sw_batch_size=cfg.sw_batch_size,
            predictor=model,
            overlap=cfg.overlap,
            mode=cfg.sw_mode,
        )

        probs = torch.sigmoid(logits)
        pred_vessel = (probs[:, 0:1] > 0.5).float()
        pred_aneurysm = (probs[:, 1:2] > 0.5).float()

        # MONAI DiceMetric expects y_pred and y with matching channel dims; include_background=False -> for channel=1 it works
        dice(pred_vessel, vessel_gt)
        v = dice.aggregate().detach().cpu().numpy()
        dice.reset()
        dice(pred_aneurysm, aneurysm)
        a = dice.aggregate().detach().cpu().numpy()
        dice.reset()

        vessel_dices.append(float(np.nanmean(v)))
        aneurysm_dices.append(float(np.nanmean(a)))

    metrics = {
        "dice_vessel": float(np.nanmean(vessel_dices)) if vessel_dices else float("nan"),
        "dice_aneurysm": float(np.nanmean(aneurysm_dices)) if aneurysm_dices else float("nan"),
    }
    # Primary score: aneurysm Dice
    metrics["score_primary"] = metrics["dice_aneurysm"]
    return metrics


# -------------------------
# Export utilities (val predictions + overlays + risk report)
# -------------------------

def _connected_components(mask: np.ndarray) -> List[np.ndarray]:
    """
    Simple connected components using scipy if available; fallback to a single component.
    mask: (D,H,W) boolean
    returns list of boolean masks per component
    """
    try:
        import scipy.ndimage as ndi  # type: ignore
        lab, n = ndi.label(mask.astype(np.uint8))
        comps = []
        for i in range(1, n + 1):
            comps.append(lab == i)
        return comps
    except Exception:
        return [mask]


def _bbox_diameter_mm(comp: np.ndarray, spacing: Tuple[float, float, float]) -> float:
    zz, yy, xx = np.where(comp)
    if zz.size == 0:
        return 0.0
    z0, z1 = int(zz.min()), int(zz.max())
    y0, y1 = int(yy.min()), int(yy.max())
    x0, x1 = int(xx.min()), int(xx.max())
    dz = (z1 - z0 + 1) * spacing[0]
    dy = (y1 - y0 + 1) * spacing[1]
    dx = (x1 - x0 + 1) * spacing[2]
    return float(max(dz, dy, dx))


def _volume_mm3(mask: np.ndarray, spacing: Tuple[float, float, float]) -> float:
    vox = float(mask.sum())
    return vox * float(spacing[0] * spacing[1] * spacing[2])


def _heuristic_risk_index(prob_mean: float, max_diam_mm: float, volume_mm3: float) -> float:
    """
    Heuristic "risk index" 0-100 (NOT a clinical score).
    Higher if: higher model confidence + larger size/volume.
    """
    # Normalize rough scales:
    s = 0.0
    s += 2.0 * (prob_mean - 0.5)                # -1..+1
    s += 0.15 * (max_diam_mm - 5.0)             # 5mm baseline
    s += 0.0008 * (volume_mm3 - 50.0)           # 50mm^3 baseline
    # Logistic to 0..100
    risk = 100.0 / (1.0 + math.exp(-s))
    return float(max(0.0, min(100.0, risk)))


def _save_nifti_or_npy(out_path: str, arr: np.ndarray, ref_meta: Optional[dict], default_spacing: Tuple[float, float, float]):
    """
    Saves prediction arrays:
      - If .nii/.nii.gz and nibabel available: write NIfTI with affine from ref_meta.
      - Else: writes .npy.
    """
    out_path = str(out_path)
    lower = out_path.lower()
    if lower.endswith(".nii") or lower.endswith(".nii.gz"):
        try:
            import nibabel as nib  # type: ignore
            affine = None
            if ref_meta and isinstance(ref_meta, dict) and "affine" in ref_meta:
                affine = ref_meta["affine"]
            if affine is None:
                affine = np.eye(4)
                # embed spacing if known
                affine[0, 0] = default_spacing[2]
                affine[1, 1] = default_spacing[1]
                affine[2, 2] = default_spacing[0]
            img = nib.Nifti1Image(arr.astype(np.float32), affine=affine)
            nib.save(img, out_path)
            return
        except Exception as exc:
            print(f"[warn] Failed to write NIfTI ({out_path}): {exc}. Falling back to .npy")
            out_path = out_path + ".npy"

    np.save(out_path, arr.astype(np.float32))


def _save_overlay_png(png_path: str, image: np.ndarray, vessel: np.ndarray, aneurysm: np.ndarray):
    """
    Saves a simple max-intensity-projection overlay PNG.
    image: (D,H,W) float
    vessel/aneurysm: (D,H,W) bool
    """
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        print("[warn] matplotlib not installed; skipping overlay PNG export.")
        return

    # MIP over depth
    mip = image.max(axis=0)
    # normalize for visualization
    p1, p99 = np.percentile(mip, [1, 99])
    mipn = np.clip((mip - p1) / (p99 - p1 + 1e-6), 0, 1)

    v_mip = vessel.max(axis=0)
    a_mip = aneurysm.max(axis=0)

    # RGB overlay
    rgb = np.stack([mipn, mipn, mipn], axis=-1)
    rgb[..., 1] = np.clip(rgb[..., 1] + 0.6 * v_mip, 0, 1)  # green
    rgb[..., 0] = np.clip(rgb[..., 0] + 0.8 * a_mip, 0, 1)  # red

    plt.figure(figsize=(7, 7))
    plt.imshow(rgb)
    plt.axis("off")
    plt.tight_layout(pad=0)
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    plt.savefig(png_path, dpi=160, bbox_inches="tight", pad_inches=0)
    plt.close()


@torch.inference_mode()
def export_validation_outputs(cfg: Config, model: torch.nn.Module, cases: List[Dict[str, Optional[str]]], device: torch.device, use_tensor: bool, tag: str):
    """
    Runs inference per-volume (not patches) on a subset of validation cases, saves:
      - aneurysm_prob, aneurysm_mask
      - vessel_prob, vessel_mask
      - overlay PNG
      - risk_report.csv/json
    """
    model.eval()
    export_dir = os.path.join(cfg.out_dir, "val_exports", tag)
    os.makedirs(export_dir, exist_ok=True)

    rows = []
    max_cases = min(cfg.export_max_cases, len(cases))
    subset = cases[:max_cases]

    for case in tqdm(subset, desc=f"Exporting val outputs ({tag})"):
        img_path = str(case["image"])
        case_id = str(case.get("case_id") or _strip_known_ext(os.path.basename(img_path)))
        out_case_dir = os.path.join(export_dir, case_id)
        os.makedirs(out_case_dir, exist_ok=True)

        # Load full volume (and optional tensor) with metadata
        img_arr, img_meta = _load_array_with_meta(img_path)
        img_arr = np.asarray(img_arr)
        # ensure channel-first
        if img_arr.ndim == 3:
            img_cf = img_arr[None, ...]
        elif img_arr.ndim == 4:
            ch_dim = _infer_channel_dim(img_arr)
            if ch_dim == 0:
                img_cf = img_arr
            else:
                img_cf = np.moveaxis(img_arr, -1, 0)
        else:
            raise ValueError(f"Unsupported image shape: {img_arr.shape}")

        # Intensity normalize similarly to training (percentile to [0,1])
        img0 = img_cf[0]
        lo, hi = np.percentile(img0, [0.5, 99.5])
        img0n = np.clip((img0 - lo) / (hi - lo + 1e-6), 0, 1)
        img_cf = img_cf.copy()
        img_cf[0] = img0n

        spacing = tuple(img_meta.get("spacing", cfg.default_spacing_mm)) if isinstance(img_meta, dict) else cfg.default_spacing_mm

        x = torch.from_numpy(img_cf.astype(np.float32)).unsqueeze(0).to(device)

        if use_tensor:
            ten_path = case.get("tensor")
            if ten_path:
                ten_arr, _ = _load_array_with_meta(str(ten_path))
                ten_arr = np.asarray(ten_arr)
                if ten_arr.ndim == 3:
                    ten_cf = ten_arr[None, ...]
                elif ten_arr.ndim == 4:
                    ch_dim = _infer_channel_dim(ten_arr)
                    ten_cf = ten_arr if ch_dim == 0 else np.moveaxis(ten_arr, -1, 0)
                else:
                    raise ValueError(f"Unsupported tensor shape: {ten_arr.shape}")
                ten_t = torch.from_numpy(ten_cf.astype(np.float32)).unsqueeze(0).to(device)
                if ten_t.shape[2:] != x.shape[2:]:
                    raise ValueError(f"Tensor spatial mismatch: image={tuple(x.shape)} tensor={tuple(ten_t.shape)}")
                x = torch.cat([x, ten_t], dim=1)

        # Sliding window inference for full volume
        logits = sliding_window_inference(
            x,
            roi_size=cfg.patch_size,
            sw_batch_size=max(1, cfg.sw_batch_size),
            predictor=model,
            overlap=cfg.overlap,
            mode=cfg.sw_mode,
        )
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy()  # (2,D,H,W)

        vessel_prob = probs[0]
        aneurysm_prob = probs[1]
        vessel_mask = vessel_prob > 0.5
        aneurysm_mask = aneurysm_prob > 0.5

        # Save volumes
        _save_nifti_or_npy(os.path.join(out_case_dir, "vessel_prob.nii.gz"), vessel_prob, img_meta, cfg.default_spacing_mm)
        _save_nifti_or_npy(os.path.join(out_case_dir, "vessel_mask.nii.gz"), vessel_mask.astype(np.uint8), img_meta, cfg.default_spacing_mm)
        _save_nifti_or_npy(os.path.join(out_case_dir, "aneurysm_prob.nii.gz"), aneurysm_prob, img_meta, cfg.default_spacing_mm)
        _save_nifti_or_npy(os.path.join(out_case_dir, "aneurysm_mask.nii.gz"), aneurysm_mask.astype(np.uint8), img_meta, cfg.default_spacing_mm)

        # Overlay PNG
        _save_overlay_png(
            os.path.join(out_case_dir, "overlay_mip.png"),
            image=img0n.astype(np.float32),
            vessel=vessel_mask,
            aneurysm=aneurysm_mask,
        )

        # Risk summary from aneurysm components
        comps = _connected_components(aneurysm_mask)
        comp_stats = []
        for comp in comps:
            if comp.sum() == 0:
                continue
            v_mm3 = _volume_mm3(comp, spacing)
            d_mm = _bbox_diameter_mm(comp, spacing)
            p_mean = float(aneurysm_prob[comp].mean()) if comp.sum() > 0 else float(aneurysm_prob.mean())
            comp_stats.append((p_mean, d_mm, v_mm3))

        if comp_stats:
            # Take the most "concerning" component by diameter then prob
            comp_stats.sort(key=lambda t: (t[1], t[0]), reverse=True)
            p_mean, d_mm, v_mm3 = comp_stats[0]
        else:
            p_mean, d_mm, v_mm3 = float(aneurysm_prob.max()), 0.0, 0.0

        risk_idx = _heuristic_risk_index(p_mean, d_mm, v_mm3)

        rows.append(
            dict(
                case_id=case_id,
                image_path=img_path,
                spacing_z=spacing[0], spacing_y=spacing[1], spacing_x=spacing[2],
                aneurysm_prob_max=float(aneurysm_prob.max()),
                aneurysm_prob_mean_in_mask=float(p_mean),
                aneurysm_volume_mm3=float(v_mm3),
                aneurysm_max_diameter_mm=float(d_mm),
                risk_index_0_100=float(risk_idx),
                export_dir=out_case_dir,
            )
        )

    # Write reports
    csv_path = os.path.join(export_dir, "risk_report.csv")
    json_path = os.path.join(export_dir, "risk_report.json")

    try:
        import csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["case_id"])
            w.writeheader()
            for r in rows:
                w.writerow(r)
    except Exception as exc:
        print(f"[warn] Failed to write CSV report: {exc}")

    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
    except Exception as exc:
        print(f"[warn] Failed to write JSON report: {exc}")

    print(f"[export] Saved validation exports to: {export_dir}")
    return export_dir


# -------------------------
# DataLoaders
# -------------------------

def build_dataloaders(cfg: Config, train_cases, val_cases, train_t, val_t, device: torch.device):
    # NOTE: On Windows, CacheDataset + num_workers>0 can trigger large pickling / spawn issues.
    # If you experience that, use --cache_rate 0 or set --num_workers 0 when caching.
    if cfg.cache_rate > 0:
        train_ds = CacheDataset(train_cases, train_t, cache_rate=cfg.cache_rate, num_workers=cfg.num_workers)
        val_ds = CacheDataset(val_cases, val_t, cache_rate=min(1.0, max(cfg.cache_rate, 0.1)), num_workers=cfg.num_workers)
    else:
        train_ds = Dataset(train_cases, train_t)
        val_ds = Dataset(val_cases, val_t)

    dl_kwargs = dict(
        num_workers=cfg.num_workers,
        pin_memory=(cfg.pin_memory and device.type == "cuda"),
        collate_fn=list_data_collate,
    )

    if cfg.num_workers > 0:
        dl_kwargs["persistent_workers"] = bool(cfg.persistent_workers)
        dl_kwargs["prefetch_factor"] = int(cfg.prefetch_factor)

    # ---- Case-level balancing: oversample positives so controls don't dominate from the start ----
    sampler = None
    if cfg.pos_fraction is not None and 0.0 < float(cfg.pos_fraction) < 1.0:
        is_pos = [1 if (c.get("label") is not None) else 0 for c in train_cases]
        n_pos = sum(is_pos)
        n_neg = len(is_pos) - n_pos
        if n_pos > 0 and n_neg > 0:
            # choose weights so that P(pos) ~= pos_fraction
            # with w_neg=1: w_pos = pos_fraction*n_neg / ((1-pos_fraction)*n_pos)
            pf = float(cfg.pos_fraction)
            w_pos = (pf * float(n_neg)) / (max(1e-8, (1.0 - pf)) * float(n_pos))
            w_pos = float(max(1.0, min(w_pos, float(cfg.max_pos_weight))))
            weights = [w_pos if p == 1 else 1.0 for p in is_pos]
            sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)

            print(f"[sampler] positives={n_pos} controls={n_neg} target_pos_fraction={pf:.2f} w_pos={w_pos:.3f}")

    if sampler is None:
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, **dl_kwargs)
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, shuffle=False, **dl_kwargs)

    val_dl_kwargs = dict(dl_kwargs)
    val_dl_kwargs['pin_memory'] = False
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, **val_dl_kwargs)
    return train_loader, val_loader


# -------------------------
# Main
# -------------------------

def main():
    import argparse

    p = argparse.ArgumentParser("DIWA: Aneurysm + vessel segmentation training (MONAI) with fast validation + exports")

    # Data / output
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="./runs")

    p.add_argument(
        "--layout",
        type=str,
        default="auto",
        choices=["auto", "flat", "patient"],
        help="Dataset layout. flat=images/labels folders. patient=PatientXXXX/Img + optional Mask/Masks (including Augmented subfolders).",
    )
    p.add_argument(
        "--missing_mask",
        type=str,
        default="auto",
        choices=["auto", "error", "skip", "empty"],
        help="What to do when a mask is missing. empty=treat as control (zero mask). In patient layout, default is empty.",
    )

    # Model / training
    p.add_argument("--model", type=str, default="segresnet", choices=["segresnet", "unet", "swinunetr"])
    p.add_argument("--max_epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--base_channels", type=int, default=32)
    p.add_argument("--patch", type=int, nargs=3, default=[96, 96, 96])
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_samples", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=1)

    # Performance
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--prefetch_factor", type=int, default=2)
    p.add_argument("--cache_rate", type=float, default=0.2)
    p.add_argument("--pin_memory", type=int, default=-1, choices=[-1, 0, 1], help="Pin memory for faster GPU transfers. -1=auto (off on Windows), 0=off, 1=on.")
    p.add_argument("--auto_tune", action="store_true", help="Auto-tune workers/threads to a high but safe value.")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (PyTorch 2+).")
    p.add_argument("--no_tf32", action="store_true", help="Disable TF32 acceleration.")
    p.add_argument("--no_amp", action="store_true", help="Disable mixed precision AMP.")

    # Validation / export
    p.add_argument("--validate_every", type=int, default=5)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--overlap", type=float, default=0.25)
    p.add_argument("--sw_batch_size", type=int, default=2)
    p.add_argument("--sw_mode", type=str, default="constant", choices=["constant", "gaussian"])
    p.add_argument("--no_export", action="store_true", help="Disable validation export outputs (masks/overlays/risk report).")
    p.add_argument("--export_max_cases", type=int, default=12)

    # Extra inputs
    p.add_argument("--use_tensor", action="store_true", help="Force using tensors/ folder as additional input channels (if present).")
    p.add_argument("--use_vessel_input", action="store_true", help="Use precomputed vessel map/probability as an extra INPUT channel (from a separate vessel model).")
    p.add_argument("--vessel_input_dirname", type=str, default="vessel_prob", help="Folder name under data_root (flat) or patient root containing vessel input volumes aligned to images.")
    p.add_argument("--missing_vessel_input", type=str, default="error", choices=["error", "skip", "zero"], help="If use_vessel_input is enabled but vessel maps are missing: error/skip/zero-fill.")

    # Misc
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_fraction", type=float, default=0.15)
    p.add_argument("--pos_fraction", type=float, default=0.50, help="Oversample positive (mask-present) cases so they are this fraction of training samples per epoch. 0 disables weighted sampling.")
    p.add_argument("--max_pos_weight", type=float, default=20.0, help="Clamp the positive-case oversampling weight (stability guard).")
    p.add_argument("--resume", action="store_true", help="Resume from out_dir/last.pth if present.")

    p.add_argument("--resume_path", type=str, default="", help="Optional path to a checkpoint or weights .pth to load (overrides --resume). Useful to roll back to a known-good weights_epoch_XXXX.pth.")
    p.add_argument("--resume_epoch", type=int, default=-1, help="If --resume_path points to weights-only (state_dict) checkpoint, set this to the last completed epoch (e.g. 40) so training continues at resume_epoch+1.")
    p.add_argument("--clip_grad_norm", type=float, default=5.0, help="Gradient clipping max norm (stability).")
    p.add_argument("--vessel_loss_weight", type=float, default=0.0, help="Aux vessel loss weight. Set >0 only if you truly have vessel ground-truth labels.")
    args = p.parse_args()

    cfg = Config(
        data_root=args.data_root,
        out_dir=args.out_dir,
        model=args.model,
        max_epochs=args.max_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        clip_grad_norm=float(args.clip_grad_norm),
        vessel_loss_weight=float(args.vessel_loss_weight),
        base_channels=args.base_channels,
        patch_size=tuple(args.patch),
        batch_size=args.batch_size,
        num_samples_per_volume=args.num_samples,
        grad_accum_steps=max(1, int(args.grad_accum)),
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        cache_rate=args.cache_rate,
        pin_memory=(False if (args.pin_memory==0) else (True if (args.pin_memory==1) else (os.name!='nt'))),
        validate_every=args.validate_every,
        save_every=args.save_every,
        overlap=args.overlap,
        sw_batch_size=args.sw_batch_size,
        sw_mode=args.sw_mode,
        compile_model=bool(args.compile),
        allow_tf32=not bool(args.no_tf32),
        use_amp=not bool(args.no_amp),
        export_val_outputs=not bool(args.no_export),
        export_max_cases=int(args.export_max_cases),
        seed=args.seed,
        val_fraction=args.val_fraction,
        pos_fraction=float(args.pos_fraction),
        max_pos_weight=float(args.max_pos_weight),
        resume=bool(args.resume),
        resume_path=str(args.resume_path).strip(),
        resume_epoch=int(args.resume_epoch),
        use_vessel_input=bool(args.use_vessel_input),
        vessel_input_dirname=str(args.vessel_input_dirname).strip(),
        missing_vessel_input=str(args.missing_vessel_input).strip(),
    )

    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    configure_torch_for_speed(cfg, device, auto_tune=bool(args.auto_tune))
    print(f"Runtime: num_workers={cfg.num_workers}  (hint: increase/decrease if you see stalls)")

    tensors_dir = os.path.join(cfg.data_root, cfg.tensors_dirname)

    layout = str(args.layout).lower()
    if layout == "auto":
        images_dir_guess = os.path.join(cfg.data_root, cfg.images_dirname)
        if os.path.isdir(images_dir_guess):
            layout = "flat"
        elif _looks_like_patient_layout(cfg.data_root):
            layout = "patient"
        else:
            layout = "flat"

    missing_mask = str(args.missing_mask).lower()
    if missing_mask == "auto":
        missing_mask = "empty" if layout == "patient" else "error"

    print(f"Layout: {layout} | missing_mask: {missing_mask}")

    if layout == "flat":
        images_dir = os.path.join(cfg.data_root, cfg.images_dirname)
        labels_dir = os.path.join(cfg.data_root, cfg.aneurysm_labels_dirname)
        vessels_dir = os.path.join(cfg.data_root, cfg.vessels_dirname)
        cases = list_cases(images_dir, labels_dir, vessels_dir, tensors_dir, missing_mask=missing_mask)
        # ensure unique ids exist
        for c in cases:
            if not c.get("case_id"):
                c["case_id"] = _strip_known_ext(os.path.basename(str(c["image"])))
    else:
        cases = list_cases_patient_layout(cfg.data_root, tensors_dir, missing_mask=missing_mask)



    # Detect tensor inputs
    detected_tensor = any(("tensor" in c and c["tensor"] is not None) for c in cases)
    use_tensor = bool(args.use_tensor) or detected_tensor
    tensor_channels = 0
    if use_tensor and detected_tensor:
        first_tensor = next(c["tensor"] for c in cases if c.get("tensor"))
        tensor_channels = infer_tensor_channels(str(first_tensor))
        print(f"Tensor inputs detected: tensor_channels={tensor_channels}")
    elif bool(args.use_tensor) and not detected_tensor:
        print("[warn] --use_tensor set but no tensors found; continuing without tensor input.")
        use_tensor = False

    # Optional vessel-as-input (from separate vessel model)
    use_vessel_input = bool(cfg.use_vessel_input)
    if use_vessel_input:
        cases = _attach_vessel_input_paths(
            cases,
            data_root=cfg.data_root,
            layout=layout,
            vessel_input_dirname=cfg.vessel_input_dirname,
            missing_vessel_input=cfg.missing_vessel_input,
        )
        # Infer vessel input channels if we have at least one file; otherwise assume 1 (zero-filled)
        vessel_channels = 1
        first_vin = next((c.get("vessel_in") for c in cases if c.get("vessel_in")), None)
        if first_vin:
            try:
                vessel_channels = infer_volume_channels(str(first_vin))
            except Exception:
                vessel_channels = 1
        print(f"Vessel-as-input: enabled | channels={vessel_channels} | missing_policy={cfg.missing_vessel_input}")
    else:
        vessel_channels = 0

    in_channels = 1 + (tensor_channels if use_tensor else 0) + vessel_channels

    train_cases, val_cases = (split_cases_grouped(cases, cfg.val_fraction, cfg.seed) if layout == "patient" else split_cases(cases, cfg.val_fraction, cfg.seed))
    print(f"Cases: total={len(cases)} train={len(train_cases)} val={len(val_cases)}")
    print(f"Patch={cfg.patch_size} base_channels={cfg.base_channels} batch={cfg.batch_size} samples/vol={cfg.num_samples_per_volume}")

    train_t, val_t = build_transforms(cfg, use_tensor=use_tensor, use_vessel_input=use_vessel_input)
    train_loader, val_loader = build_dataloaders(cfg, train_cases, val_cases, train_t, val_t, device)

    model = build_model(cfg, device, in_channels=in_channels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # AMP scaler (torch.cuda.amp.GradScaler is deprecated in newer torch; torch.amp.GradScaler preferred)
    if cfg.use_amp and device.type == "cuda":
        try:
            scaler = torch.amp.GradScaler("cuda")
        except Exception:
            scaler = torch.cuda.amp.GradScaler(enabled=True)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=False)

    os.makedirs(cfg.out_dir, exist_ok=True)

    # Resume
    start_epoch, best_score = try_resume(cfg, model, optimizer, scaler)
    if start_epoch == 0 and (not getattr(cfg, 'resume', False)) and (not getattr(cfg, 'resume_path', '')):
        # Save initial checkpoint so you can resume even if it crashes early
        save_checkpoint(cfg.out_dir, model, optimizer, scaler, epoch=0, best_score=best_score, cfg=cfg, tag="last")

    # Training loop
    global_step = 0
    for epoch in range(start_epoch + 1, cfg.max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        steps = 0
        t0 = time.time()

        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.max_epochs}", leave=False)

        for batch in pbar:
            x, aneurysm, vessel_gt, has_vessel = pack_inputs(batch, device, use_tensor, use_vessel_input, cfg.missing_vessel_input)
            with torch.cuda.amp.autocast(enabled=(scaler.is_enabled()), dtype=torch.float16):
                logits = model(x)
                loss, stats = compute_loss(cfg, logits, aneurysm, vessel_gt, has_vessel)
                loss = loss / float(cfg.grad_accum_steps)

            # Stability guard: skip non-finite losses (prevents NaN poisoning).
            if not torch.isfinite(loss):
                print(f"[warn] non-finite loss detected at global_step={global_step}. Skipping batch.")
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()

            steps += 1
            global_step += 1

            if steps % cfg.grad_accum_steps == 0:
                if cfg.clip_grad_norm and cfg.clip_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.clip_grad_norm))

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            epoch_loss += float(loss.detach().item())
            pbar.set_postfix(
                loss=f"{(epoch_loss / max(1, steps)):.4f}",
                a=f"{stats['loss_aneurysm']:.3f}",
                v=f"{stats['loss_vessel']:.3f}",
                vg=f"{stats['vessel_gate']:.2f}",
            )

        t1 = time.time()
        train_loss = epoch_loss / max(1, steps)

        # Always save resumable checkpoint
        save_checkpoint(cfg.out_dir, model, optimizer, scaler, epoch=epoch, best_score=best_score, cfg=cfg, tag="last")

        # Save weights periodically
        if cfg.save_every > 0 and (epoch % cfg.save_every == 0 or epoch == cfg.max_epochs):
            wpath = save_weights(cfg.out_dir, model, epoch, prefix="weights")
            _rotate_checkpoints(cfg.out_dir, prefix="weights", keep_last=cfg.keep_last)
            print(f"[ckpt] saved weights: {wpath}")

        # Validate
        do_val = (epoch == 1) or (cfg.validate_every > 0 and epoch % cfg.validate_every == 0) or (epoch == cfg.max_epochs)
        if do_val:
            metrics = validate(cfg, model, val_loader, device, use_tensor=use_tensor, use_vessel_input=use_vessel_input)
            score = float(metrics["score_primary"])
            print(
                f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | "
                f"val_dice_aneurysm={metrics['dice_aneurysm']:.4f} | val_dice_vessel={metrics['dice_vessel']:.4f} | "
                f"time={t1 - t0:.1f}s"
            )

            # Save best
            if score > best_score:
                best_score = score
                best_path = os.path.join(cfg.out_dir, "best_model.pth")
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "cfg": cfg.__dict__,
                        "epoch": epoch,
                        "metrics": metrics,
                        "best_score": best_score,
                    },
                    best_path,
                )
                print(f"  [best] Saved: {best_path} (aneurysm_dice={best_score:.4f})")

                if cfg.export_val_outputs:
                    export_validation_outputs(cfg, model, val_cases, device, use_tensor=use_tensor, tag=f"best_epoch_{epoch:04d}")

        else:
            print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | (val skipped) | time={t1 - t0:.1f}s")

    print(f"Done. Best aneurysm Dice={best_score:.4f}")
    print(f"Resume checkpoint: {os.path.join(cfg.out_dir, 'last.pth')}")
    if cfg.export_val_outputs:
        export_validation_outputs(cfg, model, val_cases, device, use_tensor=use_tensor, tag="final")


if __name__ == "__main__":
    main()
