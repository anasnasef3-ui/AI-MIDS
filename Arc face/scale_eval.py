"""
scale_eval.py - Large-Scale Gallery, Open-Set FPIR, Gender/Age, and Low-Resolution Evaluation Suite.

Implements:
  1. Batched CUDA GPU extraction & .npz caching for UTKFace, TinyFace, and the
     2,814-ID Two-Case gallery/probes using promoted `aimids_crossage`
     (antelopev2 + aimids_adaface_ir101_child_ft.onnx + est_age + peri_vec +
     genderage.onnx gender logits), with live parity verification against
     FaceEngineCrossAge.embed().
  2. Gallery-Size Scaling Curve (N = 1K, 2.8K, 5K, 10K, 25K) starting from the
     2,814-ID Two-Case gallery + held-out-disjoint UTKFace distractors, reporting
     Rank-1 / Top-5 / Top-10 / Top-20 / Top-50, STRONG / possible recall, and
     real single-query FaceStore CPU ms/query.
  3. Age-Stratified Open-Set Stranger FPIR (500 held-out UTKFace strangers per
     bin: 0-12y, 13-17y, 18-59y, 60+y) testing OpenSetCalibrator up to N=25K.
  4. genderage.onnx MAE, bias, and gender accuracy audit by age decade on UTKFace.
  5. TinyFace 1:N (Probe vs Gallery_Match + Gallery_Distractor, R1/T5/T10/T20)
     under both tiny-crop fallback and strict SCRFD detection.

Results are written under `D:\\GRAD\\Project\\Main files\\Arc face\\bench_results\\scale\\`.
"""

from __future__ import annotations

import os

# Must be set before importing numpy / faiss / onnxruntime to keep Windows virtual commit bounded.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import gc
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ARC_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_DIR = os.path.dirname(ARC_DIR)
for _p in (MAIN_DIR, ARC_DIR):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, MAIN_DIR)
sys.path.insert(0, ARC_DIR)

if hasattr(sys.stdout, "reconfigure") and getattr(sys.stdout, "encoding", None):
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import faiss
import numpy as np
from insightface.utils import face_align

from bench_datasets import (
    ASSETS_DIR,
    load_fgnet_gallery,
    load_lag_cohort_identities,
    normalize_identity,
    parse_agedb_images,
    parse_caf_images,
    parse_ecaf_images,
)
from calibration import (
    CalibrationBundle,
    pool_mean_lse,
    project_subspace,
    resolve_bundle_path,
)
from face_engine_adaface_ft import FaceEngineAdaFaceFT, resolve_onnx_path
from face_engine_custom import DEFAULT_W_A, DEFAULT_W_B, compute_face_quality
from full_pipeline_eval import DEFAULT_AGEDB_IMAGES_DIR, build_unified_5dataset_plan
from store import FaceStore
from strict_eval import (
    DEFAULT_CAF_ROOT,
    DEFAULT_CALFW_ROOT,
    DEFAULT_ECAF_ROOT,
    DEFAULT_FGNET_ROOT,
    GuardError,
    get_engine_providers,
    load_cacd_finetune_identities,
    load_calfw_official,
    load_engine_lazy,
    sha256_file_if_exists,
    wilson_ci,
)


DEFAULT_UTKFACE_ROOT = os.path.join(ASSETS_DIR, "UTKFace")
DEFAULT_TINYFACE_ROOT = os.path.join(ASSETS_DIR, "TinyFace")
DEFAULT_CACHE_DIR = ARC_DIR
DEFAULT_RESULTS_DIR = os.path.join(ARC_DIR, "bench_results", "scale")

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
SCALING_NS = (1000, 2814, 5000, 10000, 25000)
UTK_STRANGER_BINS: Tuple[Tuple[str, int, int], ...] = (
    ("0-12y", 0, 12),
    ("13-17y", 13, 17),
    ("18-59y", 18, 59),
    ("60+y", 60, 200),
)
UTK_STRANGERS_PER_BIN = 500
AGE_DECADES: Tuple[Tuple[str, int, int], ...] = (
    ("0-9y", 0, 9),
    ("10-19y", 10, 19),
    ("20-29y", 20, 29),
    ("30-39y", 30, 39),
    ("40-49y", 40, 49),
    ("50-59y", 50, 59),
    ("60-69y", 60, 69),
    ("70-79y", 70, 79),
    ("80+y", 80, 200),
)

DET_MODE_NONE = 0
DET_MODE_NATIVE = 1
DET_MODE_PADDED = 2
DET_MODE_UPSCALED = 3
DET_MODE_DIRECT_CROP = 4

_UTK_RE = re.compile(r"^(\d+)_(\d+)_(\d+)(?:_.*)?$")
_UTK_RE_2 = re.compile(r"^(\d+)_(\d+)(?:_.*)?$")


# ---------------------------------------------------------------------------
# Basic Helpers
# ---------------------------------------------------------------------------


def _norm_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _norm_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    if not np.all(np.isfinite(arr)) or nrm < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / nrm).astype(np.float32)


def _norm_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms >= 1e-12, norms, 1.0)
    return np.where(norms >= 1e-12, arr / safe, 0.0).astype(np.float32)


def _clamp_q(q: Any) -> float:
    try:
        qf = float(q)
        if np.isfinite(qf):
            return float(min(max(qf, 0.25), 1.0))
    except (TypeError, ValueError):
        pass
    return 1.0


def _fuse_2(va: np.ndarray, vb: np.ndarray, wa: float = DEFAULT_W_A, wb: float = DEFAULT_W_B) -> np.ndarray:
    a = _norm_rows(va)
    b = _norm_rows(vb)
    return _norm_rows(np.concatenate([np.sqrt(wa) * a, np.sqrt(wb) * b], axis=1))


def _is_valid_vec(v: Any) -> bool:
    if v is None:
        return False
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    return arr.size > 0 and bool(np.all(np.isfinite(arr))) and float(np.linalg.norm(arr)) > 1e-6


def _read_bgr(path: str) -> Optional[np.ndarray]:
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _round_dict_floats(obj: Any, ndigits: int = 4) -> Any:
    if isinstance(obj, dict):
        return {k: _round_dict_floats(v, ndigits=ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_dict_floats(v, ndigits=ndigits) for v in obj]
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not np.isfinite(fv):
            return None
        return round(fv, ndigits)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


# ---------------------------------------------------------------------------
# Dataset Scanners (UTKFace & TinyFace)
# ---------------------------------------------------------------------------


def parse_utkface_filename(path: str) -> Optional[Dict[str, Any]]:
    """
    Parses UTKFace `<age>_<gender>_<race>_...` filenames.
    UTKFace convention: gender 0 = Male ('M'), 1 = Female ('F').
    """
    base = os.path.basename(str(path))
    stem = base.split(".", 1)[0]
    m = _UTK_RE.match(stem)
    race: Optional[int] = None
    if m:
        age = int(m.group(1))
        gender = int(m.group(2))
        r_val = int(m.group(3))
        race = r_val if 0 <= r_val <= 4 else None
    else:
        m2 = _UTK_RE_2.match(stem)
        if not m2:
            return None
        age = int(m2.group(1))
        gender = int(m2.group(2))

    if not (0 <= age <= 116) or gender not in (0, 1):
        return None
    return {
        "path": str(path),
        "age": age,
        "gender": gender,
        "sex": "M" if gender == 0 else "F",
        "race": race,
    }


def scan_utkface(root: str = DEFAULT_UTKFACE_ROOT) -> Tuple[List[Dict[str, Any]], int]:
    """Recursively scans UTKFace directory in deterministic relative-path order."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"UTKFace directory not found: {root}")
    rel_files: List[Tuple[str, str]] = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, root).replace("\\", "/")
                rel_files.append((rel.lower(), full))
    rel_files.sort(key=lambda x: x[0])

    records: List[Dict[str, Any]] = []
    skipped = 0
    for _, full in rel_files:
        parsed = parse_utkface_filename(full)
        if parsed is None:
            skipped += 1
            continue
        records.append(parsed)
    return records, skipped


def find_tinyface_testing_set(root: str = DEFAULT_TINYFACE_ROOT) -> str:
    """Locates TinyFace Testing_Set/{Probe,Gallery_Match,Gallery_Distractor}."""
    required = ("Probe", "Gallery_Match", "Gallery_Distractor")
    candidates = [
        root,
        os.path.join(root, "Testing_Set"),
        os.path.join(root, "tinyface", "Testing_Set"),
    ]
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            sub = os.path.join(root, name)
            if os.path.isdir(sub):
                candidates.append(sub)
                candidates.append(os.path.join(sub, "Testing_Set"))
    for cand in candidates:
        if os.path.isdir(cand) and all(os.path.isdir(os.path.join(cand, s)) for s in required):
            return cand
    raise FileNotFoundError(
        f"TinyFace Testing_Set/{{Probe,Gallery_Match,Gallery_Distractor}} not found under: {root}"
    )


def parse_tinyface_subject_id(rel_path: str, split_name: str) -> str:
    """
    Extracts subject_id from a TinyFace file relative to its split folder.
    Handles both nested (`<subject_id>/<file>.jpg`) and flat (`<subject_id>_<idx>.jpg`) layouts.
    Distractors are prefixed with `dist_` so they never collide with Probe/Gallery_Match IDs.
    """
    rel_norm = rel_path.replace("\\", "/").strip("/")
    parts = [p for p in rel_norm.split("/") if p]
    if split_name == "Gallery_Distractor":
        stem = os.path.splitext(rel_norm)[0]
        return f"dist_{stem}"
    if len(parts) >= 2:
        return str(parts[0])
    stem = os.path.splitext(parts[0])[0]
    if "_" in stem:
        return stem.split("_", 1)[0]
    return stem


def scan_tinyface(root: str = DEFAULT_TINYFACE_ROOT) -> Dict[str, List[Dict[str, Any]]]:
    """Scans TinyFace Testing_Set/{Probe,Gallery_Match,Gallery_Distractor} deterministically."""
    tset = find_tinyface_testing_set(root)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for split_name in ("Probe", "Gallery_Match", "Gallery_Distractor"):
        split_dir = os.path.join(tset, split_name)
        items: List[Tuple[str, str]] = []
        for dirpath, _, filenames in os.walk(split_dir):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    full = os.path.join(dirpath, fn)
                    rel = os.path.relpath(full, split_dir).replace("\\", "/")
                    items.append((rel.lower(), full))
        items.sort(key=lambda x: x[0])
        recs: List[Dict[str, Any]] = []
        for _, full in items:
            rel = os.path.relpath(full, split_dir).replace("\\", "/")
            recs.append({
                "path": full,
                "split": split_name,
                "subject_id": parse_tinyface_subject_id(rel, split_name),
            })
        out[split_name] = recs
    return out


# ---------------------------------------------------------------------------
# Batched CUDA GPU Extraction & .npz Caching
# ---------------------------------------------------------------------------


def _detect_largest_face(
    det_model: Any,
    img: np.ndarray,
    allow_tiny_crop_fallback: bool = False,
    upscale_min_px: int = 112,
    padded_first: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], int, float]:
    """
    Detects the largest face using SCRFD (matching FaceEngineAntelopeV2._faces).
    Returns (img_for_crop, bbox_for_crop, kps_for_crop, det_mode, scale_to_orig).
    """
    if img is None or img.size == 0:
        return None, None, None, DET_MODE_NONE, 1.0

    def _pick_largest(bboxes: np.ndarray, kpss: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        idx = int(np.argmax(areas))
        return bboxes[idx, :4].astype(np.float32), kpss[idx].astype(np.float32)

    def _try_native() -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float]]:
        bboxes, kpss = det_model.detect(img, max_num=0, metric="default")
        if bboxes is not None and bboxes.shape[0] > 0 and kpss is not None:
            bbox, kps = _pick_largest(bboxes, kpss)
            return img, bbox, kps, DET_MODE_NATIVE, 1.0
        return None

    def _try_padded() -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float]]:
        pad = int(0.5 * max(img.shape[:2]))
        if pad > 0:
            padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            bboxes_p, kpss_p = det_model.detect(padded, max_num=0, metric="default")
            if bboxes_p is not None and bboxes_p.shape[0] > 0 and kpss_p is not None:
                bbox, kps = _pick_largest(bboxes_p, kpss_p)
                return padded, bbox, kps, DET_MODE_PADDED, 1.0
        return None

    if padded_first:
        res = _try_padded() or _try_native()
    else:
        res = _try_native() or _try_padded()
    if res is not None:
        return res

    if allow_tiny_crop_fallback:
        h, w = img.shape[:2]
        min_side = min(h, w)
        if min_side > 0 and min_side < upscale_min_px and not padded_first:
            up_scale = float(upscale_min_px) / float(min_side)
            new_w = max(1, int(round(w * up_scale)))
            new_h = max(1, int(round(h * up_scale)))
            up = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            pad_u = int(0.5 * max(up.shape[:2]))
            up_pad = cv2.copyMakeBorder(up, pad_u, pad_u, pad_u, pad_u, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            bboxes_u, kpss_u = det_model.detect(up_pad, max_num=0, metric="default")
            if bboxes_u is not None and bboxes_u.shape[0] > 0 and kpss_u is not None:
                bbox, kps = _pick_largest(bboxes_u, kpss_u)
                return up_pad, bbox, kps, DET_MODE_UPSCALED, up_scale

        # Extreme low-res pre-cropped fallback: resize tight crop directly to 112x112
        chip_112 = cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC)
        # Canonical InsightFace 112x112 landmarks
        std_kps = np.array(
            [
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041],
            ],
            dtype=np.float32,
        )
        bbox_112 = np.array([0.0, 0.0, 112.0, 112.0], dtype=np.float32)
        return chip_112, bbox_112, std_kps, DET_MODE_DIRECT_CROP, 112.0 / max(float(min(h, w)), 1.0)

    return None, None, None, DET_MODE_NONE, 1.0


def _prepare_face_inputs(
    img_for_crop: np.ndarray,
    bbox: np.ndarray,
    kps: np.ndarray,
    det_mode: int,
    scale_to_orig: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Builds 112x112 chip, 112x112 periocular-masked chip, 96x96 genderage crop, and quality."""
    if det_mode == DET_MODE_DIRECT_CROP:
        aimg = img_for_crop if (img_for_crop.shape[0] == 112 and img_for_crop.shape[1] == 112) else cv2.resize(
            img_for_crop, (112, 112), interpolation=cv2.INTER_CUBIC
        )
    else:
        aimg = face_align.norm_crop(img_for_crop, landmark=kps, image_size=112)

    masked = aimg.copy()
    masked[72:, :, :] = 128

    bw = float(bbox[2] - bbox[0])
    bh = float(bbox[3] - bbox[1])
    cx = float((bbox[0] + bbox[2]) * 0.5)
    cy = float((bbox[1] + bbox[3]) * 0.5)
    ga_scale = 96.0 / max(max(bw, bh) * 1.5, 1e-3)
    crop96, _ = face_align.transform(img_for_crop, (cx, cy), 96, ga_scale, 0.0)

    # Quality uses original-pixel bbox scale when upscaled, matching native bbox height
    bbox_for_q = bbox / max(float(scale_to_orig), 1e-3)
    kps_for_q = kps / max(float(scale_to_orig), 1e-3)
    quality = compute_face_quality(aimg, kps_for_q, bbox_for_q)
    return aimg, masked, crop96, float(quality)


def _run_crossage_batch(
    engine: Any,
    aimgs: Sequence[np.ndarray],
    maskeds: Sequence[np.ndarray],
    crops96: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs batched Branch A (glintr100), Branch B (child_ft), and genderage.onnx on aligned crops,
    matching FaceEngineCrossAge._pack() with Flip-TTA numerically.
    """
    n = len(aimgs)
    if n == 0:
        return (
            np.empty((0, 1024), dtype=np.float32),
            np.empty((0, 1024), dtype=np.float32),
            np.full((0,), np.nan, dtype=np.float32),
            np.full((0, 2), np.nan, dtype=np.float32),
        )

    use_tta = bool(getattr(engine, "use_tta", True))
    w_a = float(getattr(engine, "w_a", DEFAULT_W_A))
    w_b = float(getattr(engine, "w_b", DEFAULT_W_B))

    rec_a = engine.antelope.rec_model
    sess_a = rec_a.session
    in_a = rec_a.input_name
    out_a = rec_a.output_names[0]
    mean_a = rec_a.input_mean
    std_a = rec_a.input_std
    sz_a = rec_a.input_size

    sess_b = engine.adaface.ort_session
    in_b = engine.adaface.input_name
    out_b = engine.adaface.output_name

    def _run_a(chips: Sequence[np.ndarray]) -> np.ndarray:
        blob1 = cv2.dnn.blobFromImages(list(chips), 1.0 / std_a, sz_a, (mean_a, mean_a, mean_a), swapRB=True)
        e1 = _norm_rows(sess_a.run([out_a], {in_a: blob1})[0])
        if not use_tta:
            return e1
        flips = [cv2.flip(c, 1) for c in chips]
        blob2 = cv2.dnn.blobFromImages(flips, 1.0 / std_a, sz_a, (mean_a, mean_a, mean_a), swapRB=True)
        e2 = _norm_rows(sess_a.run([out_a], {in_a: blob2})[0])
        return _norm_rows(e1 + e2)

    def _run_b(chips: Sequence[np.ndarray]) -> np.ndarray:
        b1 = np.stack([FaceEngineAdaFaceFT.chip_bgr_to_rgb_chw(c) for c in chips], axis=0)
        e1 = _norm_rows(sess_b.run([out_b], {in_b: b1})[0])
        if not use_tta:
            return e1
        b2 = np.stack([FaceEngineAdaFaceFT.chip_bgr_to_rgb_chw(cv2.flip(c, 1)) for c in chips], axis=0)
        e2 = _norm_rows(sess_b.run([out_b], {in_b: b2})[0])
        return _norm_rows(e1 + e2)

    emb_a = _run_a(aimgs)
    emb_b = _run_b(aimgs)
    embs = _fuse_2(emb_a, emb_b, wa=w_a, wb=w_b)

    peri_a = _run_a(maskeds)
    peri_b = _run_b(maskeds)
    peris = _fuse_2(peri_a, peri_b, wa=w_a, wb=w_b)

    est_ages = np.full(n, np.nan, dtype=np.float32)
    gender_logits = np.full((n, 2), np.nan, dtype=np.float32)
    ga_sess = getattr(engine, "_genderage_sess", None)
    if ga_sess is not None:
        ga_in = engine._genderage_input_name
        ga_out = engine._genderage_output_name
        blob_ga = cv2.dnn.blobFromImages(list(crops96), 1.0, (96, 96), (0.0, 0.0, 0.0), swapRB=True)
        preds = np.asarray(ga_sess.run([ga_out], {ga_in: blob_ga})[0], dtype=np.float32)
        if preds.ndim == 1:
            preds = preds.reshape(1, -1)
        if preds.shape[0] == n and preds.shape[1] >= 3:
            gender_logits = preds[:, :2].astype(np.float32)
            est_ages = np.clip(preds[:, 2] * 100.0, 0.0, 100.0).astype(np.float32)

    return embs, peris, est_ages, gender_logits


def _save_npz_atomic(path: str, payload: Dict[str, Any], compressed: bool = True) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp.npz"
    if compressed:
        np.savez_compressed(tmp_path, **payload)
    else:
        np.savez(tmp_path, **payload)
    os.replace(tmp_path, path)


def load_crossage_scale_cache(cache_path: str) -> Dict[str, Any]:
    """Loads an extracted scale .npz cache into memory."""
    if not os.path.isfile(cache_path):
        raise FileNotFoundError(f"Scale cache not found: {cache_path}")
    with np.load(cache_path, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}
    return data


def cache_matches_records(cache_path: str, paths: Sequence[str], expected_onnx_sha: Optional[str]) -> bool:
    """Checks if an existing .npz cache matches exact ordered paths and child_ft ONNX SHA-256."""
    if not os.path.isfile(cache_path):
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as d:
            required = ("paths", "embeddings", "peri_vecs", "est_ages", "gender_logits", "qualities", "has_face", "det_mode")
            if any(k not in d for k in required):
                return False
            cached_paths = d["paths"].tolist()
            if len(cached_paths) != len(paths):
                return False
            if [_norm_key(p) for p in cached_paths] != [_norm_key(p) for p in paths]:
                return False
            if expected_onnx_sha and "onnx_sha256" in d:
                if str(d["onnx_sha256"][0]) != expected_onnx_sha:
                    return False
            return True
    except Exception:
        return False


def verify_cache_engine_parity(
    cache_data: Dict[str, Any],
    engine: Any,
    sample_n: int = 8,
    seed: int = 42,
    min_cos: float = 0.999,
) -> Dict[str, Any]:
    """
    Verifies cached embeddings, peri_vecs, and est_ages against live `engine.embed()`
    on native/padded detected images.
    """
    det_modes = cache_data["det_mode"]
    paths = cache_data["paths"].tolist()
    eligible = [i for i, m in enumerate(det_modes.tolist()) if m in (DET_MODE_NATIVE, DET_MODE_PADDED)]
    if not eligible:
        return {"checked": 0, "min_emb_cos": None, "min_peri_cos": None, "max_age_diff": None}

    rng = np.random.default_rng(seed)
    pick = rng.choice(eligible, size=min(int(sample_n), len(eligible)), replace=False).tolist()
    emb_cos: List[float] = []
    peri_cos: List[float] = []
    age_diffs: List[float] = []

    for idx in pick:
        res = engine.embed(paths[idx])
        if res is None:
            raise GuardError(f"Parity check failed: live engine.embed returned None for {paths[idx]}")
        c_emb = _norm_vec(cache_data["embeddings"][idx])
        l_emb = _norm_vec(res["embedding"])
        cos_e = float(np.dot(c_emb, l_emb))
        emb_cos.append(cos_e)
        if cos_e < min_cos:
            raise GuardError(f"Embedding parity failure on {paths[idx]}: cos={cos_e:.6f} < {min_cos}")

        if res.get("peri_vec") is not None:
            c_p = _norm_vec(cache_data["peri_vecs"][idx])
            l_p = _norm_vec(res["peri_vec"])
            cos_p = float(np.dot(c_p, l_p))
            peri_cos.append(cos_p)
            if cos_p < min_cos:
                raise GuardError(f"Periocular parity failure on {paths[idx]}: cos={cos_p:.6f} < {min_cos}")

        if res.get("est_age") is not None and np.isfinite(cache_data["est_ages"][idx]):
            diff_a = abs(float(cache_data["est_ages"][idx]) - float(res["est_age"]))
            age_diffs.append(diff_a)
            if diff_a > 0.05:
                raise GuardError(f"est_age parity failure on {paths[idx]}: diff={diff_a:.4f}")

    return {
        "checked": len(pick),
        "min_emb_cos": round(min(emb_cos), 6) if emb_cos else None,
        "min_peri_cos": round(min(peri_cos), 6) if peri_cos else None,
        "max_age_diff": round(max(age_diffs), 6) if age_diffs else None,
    }


def load_strict_child_ft_seed_map(
    cache_dir: str = DEFAULT_CACHE_DIR,
    onnx_path: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Loads pre-extracted `aimids_crossage` (child_ft) + `_v3meta.npz` sidecars from
    strict_eval caches (`fgnet`, `caf`, `ecaf`, `calfw`) so TwoCase-2814 extraction
    only needs to compute remaining datasets (e.g. AgeDB).
    """
    from strict_eval import get_cache_path as se_get_cache_path, get_v3_meta_path, resolve_strict_cache_tag

    eff_onnx, model_tag = resolve_strict_cache_tag("aimids_crossage", onnx_path=None)
    seed_map: Dict[str, Dict[str, Any]] = {}
    for ds_tag in ("fgnet", "caf", "ecaf", "calfw"):
        cp = se_get_cache_path(
            cache_dir, ds_tag, "aimids_crossage", use_tta=True,
            onnx_path=None if model_tag else eff_onnx, model_tag=model_tag,
        )
        mp = get_v3_meta_path(cp)
        if not (os.path.isfile(cp) and os.path.isfile(mp)):
            continue
        try:
            with np.load(cp, allow_pickle=False) as d, np.load(mp, allow_pickle=False) as m:
                paths_d = d["paths"].tolist()
                paths_m = m["paths"].tolist()
                if len(paths_d) != len(paths_m):
                    continue
                embs = d["embeddings"]
                quals = d["qualities"] if "qualities" in d else np.ones(len(paths_d), dtype=np.float32)
                hf = d["has_face"].astype(bool) if "has_face" in d else np.ones(len(paths_d), dtype=bool)
                eas = m["est_ages"]
                peris = m["peri_vecs"]
                has_peri = m["has_peri"].astype(bool) if "has_peri" in m else np.ones(len(paths_m), dtype=bool)
                for p, pm, e, q, ok_f, ea, pv, ok_p in zip(paths_d, paths_m, embs, quals, hf, eas, peris, has_peri):
                    if _norm_key(p) != _norm_key(pm):
                        continue
                    if not ok_f or not _is_valid_vec(e):
                        continue
                    seed_map[_norm_key(p)] = {
                        "embedding": _norm_vec(e),
                        "quality": _clamp_q(q),
                        "est_age": float(ea) if np.isfinite(ea) else np.nan,
                        "peri_vec": _norm_vec(pv) if (ok_p and _is_valid_vec(pv)) else np.zeros(1024, dtype=np.float32),
                    }
        except Exception:
            continue
    return seed_map


def extract_dataset_crossage_cache(
    name: str,
    paths: Sequence[str],
    cache_path: str,
    engine_factory: Optional[Callable[[], Any]] = None,
    batch_size: int = 64,
    allow_tiny_crop_fallback: bool = False,
    padded_first: bool = False,
    seed_map: Optional[Dict[str, Dict[str, Any]]] = None,
    checkpoint_every: int = 10000,
    extra_arrays: Optional[Dict[str, np.ndarray]] = None,
    onnx_sha256: Optional[str] = None,
    verify_sample: int = 8,
    batch_runner: Optional[Callable[[Any, Sequence[np.ndarray], Sequence[np.ndarray], Sequence[np.ndarray]], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
    face_detector: Optional[Callable[[Any, np.ndarray, bool], Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], int, float]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Extracts and caches full `aimids_crossage` vectors + sidecars for `paths`.
    Supports resumable checkpointing every `checkpoint_every` images and skips work
    if `cache_path` already matches `paths` and `onnx_sha256`.
    """
    n_total = len(paths)
    if cache_matches_records(cache_path, paths, onnx_sha256):
        data = load_crossage_scale_cache(cache_path)
        det_modes = data["det_mode"]
        summary = {
            "name": name,
            "cache_path": cache_path,
            "reused_cache": True,
            "total": n_total,
            "has_face": int(np.sum(data["has_face"].astype(bool))),
            "det_native": int(np.sum(det_modes == DET_MODE_NATIVE)),
            "det_padded": int(np.sum(det_modes == DET_MODE_PADDED)),
            "det_upscaled": int(np.sum(det_modes == DET_MODE_UPSCALED)),
            "det_direct_crop": int(np.sum(det_modes == DET_MODE_DIRECT_CROP)),
            "det_none": int(np.sum(det_modes == DET_MODE_NONE)),
        }
        return data, summary

    part_path = cache_path + ".part.npz"
    done_count = 0
    embeddings = np.zeros((n_total, 1024), dtype=np.float32)
    peri_vecs = np.zeros((n_total, 1024), dtype=np.float32)
    est_ages = np.full(n_total, np.nan, dtype=np.float32)
    gender_logits = np.full((n_total, 2), np.nan, dtype=np.float32)
    qualities = np.ones(n_total, dtype=np.float32)
    has_face = np.zeros(n_total, dtype=bool)
    det_mode = np.zeros(n_total, dtype=np.int8)

    if os.path.isfile(part_path):
        try:
            with np.load(part_path, allow_pickle=False) as pd:
                if (
                    "done_count" in pd
                    and len(pd["paths"]) == n_total
                    and [_norm_key(p) for p in pd["paths"].tolist()] == [_norm_key(p) for p in paths]
                    and (not onnx_sha256 or str(pd["onnx_sha256"][0]) == onnx_sha256)
                ):
                    done_count = int(pd["done_count"][0])
                    embeddings[:done_count] = pd["embeddings"][:done_count]
                    peri_vecs[:done_count] = pd["peri_vecs"][:done_count]
                    est_ages[:done_count] = pd["est_ages"][:done_count]
                    gender_logits[:done_count] = pd["gender_logits"][:done_count]
                    qualities[:done_count] = pd["qualities"][:done_count]
                    has_face[:done_count] = pd["has_face"][:done_count]
                    det_mode[:done_count] = pd["det_mode"][:done_count]
                    print(f">> [{name}] Resuming extraction from checkpoint {done_count}/{n_total}...", flush=True)
        except Exception:
            done_count = 0

    if engine_factory is None:
        raise ValueError("engine_factory is required when cache needs extraction")

    seeded_flags = np.zeros(n_total, dtype=bool)
    seeded_count = 0
    if seed_map:
        for i, p in enumerate(paths):
            if i < done_count:
                continue
            item = seed_map.get(_norm_key(p))
            if item is not None:
                embeddings[i] = item["embedding"]
                peri_vecs[i] = item["peri_vec"]
                est_ages[i] = item["est_age"]
                qualities[i] = item["quality"]
                has_face[i] = True
                det_mode[i] = DET_MODE_NATIVE
                seeded_flags[i] = True
                seeded_count += 1
        if seeded_count > 0:
            print(f">> [{name}] Seeded {seeded_count}/{n_total} images from existing child_ft caches.", flush=True)

    engine = engine_factory()
    runner = batch_runner or _run_crossage_batch
    detector = face_detector or (
        lambda eng, im, allow_fb: _detect_largest_face(
            eng.antelope.app.det_model, im, allow_tiny_crop_fallback=allow_fb, padded_first=padded_first
        )
    )

    t0 = time.perf_counter()
    pending_idx: List[int] = []
    pending_aimg: List[np.ndarray] = []
    pending_masked: List[np.ndarray] = []
    pending_crop96: List[np.ndarray] = []
    pending_qual: List[float] = []
    pending_mode: List[int] = []

    def _flush_batch() -> None:
        if not pending_idx:
            return
        embs, peris, ages, glog = runner(engine, pending_aimg, pending_masked, pending_crop96)
        for k, idx_val in enumerate(pending_idx):
            embeddings[idx_val] = embs[k]
            peri_vecs[idx_val] = peris[k]
            est_ages[idx_val] = ages[k]
            gender_logits[idx_val] = glog[k]
            qualities[idx_val] = pending_qual[k]
            has_face[idx_val] = True
            det_mode[idx_val] = pending_mode[k]
        pending_idx.clear()
        pending_aimg.clear()
        pending_masked.clear()
        pending_crop96.clear()
        pending_qual.clear()
        pending_mode.clear()

    def _build_payload(extra_done: Optional[int] = None) -> Dict[str, Any]:
        pl: Dict[str, Any] = {
            "paths": np.array(list(paths)),
            "embeddings": embeddings,
            "peri_vecs": peri_vecs,
            "est_ages": est_ages,
            "gender_logits": gender_logits,
            "qualities": qualities,
            "has_face": has_face,
            "det_mode": det_mode,
            "onnx_sha256": np.array([onnx_sha256 or "unknown"]),
        }
        if extra_arrays:
            pl.update(extra_arrays)
        if extra_done is not None:
            pl["done_count"] = np.array([extra_done], dtype=np.int64)
        return pl

    print(f">> [{name}] Extracting {n_total - done_count - seeded_count} images (total={n_total}, batch_size={batch_size})...", flush=True)
    for i in range(done_count, n_total):
        if seeded_flags[i]:
            processed = i + 1
            if checkpoint_every > 0 and processed % checkpoint_every == 0 and processed < n_total:
                _flush_batch()
                _save_npz_atomic(part_path, _build_payload(extra_done=processed), compressed=False)
            continue
        img = _read_bgr(paths[i])
        if img is not None:
            img_c, bbox, kps, dmode, sc_orig = detector(engine, img, allow_tiny_crop_fallback)
            if img_c is not None and bbox is not None and kps is not None:
                aimg, masked, crop96, q_val = _prepare_face_inputs(img_c, bbox, kps, dmode, sc_orig)
                pending_idx.append(i)
                pending_aimg.append(aimg)
                pending_masked.append(masked)
                pending_crop96.append(crop96)
                pending_qual.append(q_val)
                pending_mode.append(dmode)

        if len(pending_idx) >= batch_size:
            _flush_batch()

        processed = i + 1
        if checkpoint_every > 0 and processed % checkpoint_every == 0 and processed < n_total:
            _flush_batch()
            _save_npz_atomic(part_path, _build_payload(extra_done=processed), compressed=False)
            el = max(time.perf_counter() - t0, 1e-6)
            rate = (processed - done_count) / el
            print(f"   [{name}] {processed}/{n_total} ({rate:.1f} img/s) | faces={int(np.sum(has_face[:processed]))}", flush=True)

    _flush_batch()
    final_payload = _build_payload(extra_done=None)
    _save_npz_atomic(cache_path, final_payload, compressed=True)
    if os.path.isfile(part_path):
        try:
            os.remove(part_path)
        except OSError:
            pass

    parity_info = {"checked": 0}
    if verify_sample > 0 and hasattr(engine, "embed"):
        parity_info = verify_cache_engine_parity(final_payload, engine, sample_n=verify_sample)

    summary = {
        "name": name,
        "cache_path": cache_path,
        "reused_cache": False,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total": n_total,
        "has_face": int(np.sum(has_face)),
        "det_native": int(np.sum(det_mode == DET_MODE_NATIVE)),
        "det_padded": int(np.sum(det_mode == DET_MODE_PADDED)),
        "det_upscaled": int(np.sum(det_mode == DET_MODE_UPSCALED)),
        "det_direct_crop": int(np.sum(det_mode == DET_MODE_DIRECT_CROP)),
        "det_none": int(np.sum(det_mode == DET_MODE_NONE)),
        "parity": parity_info,
    }
    print(
        f">> [{name}] Cached {n_total} images ({summary['has_face']} faces) -> {cache_path} "
        f"in {summary['elapsed_sec']}s",
        flush=True,
    )
    return final_payload, summary


# ---------------------------------------------------------------------------
# UTKFace Stratified Split (500/bin Strangers + Disjoint Distractors)
# ---------------------------------------------------------------------------


def build_utkface_stranger_and_distractor_splits(
    records: Sequence[Dict[str, Any]],
    has_face_mask: Optional[Sequence[bool]] = None,
    per_bin: int = UTK_STRANGERS_PER_BIN,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Deterministically splits detected UTKFace records into:
      - `strangers_by_bin`: {bin_name: [record_idx, ...]} with `per_bin` held-out
        strangers per age bin (0-12y, 13-17y, 18-59y, 60+y)
      - `distractors`: [record_idx, ...] strictly disjoint from all strangers
    """
    n = len(records)
    if has_face_mask is None:
        valid_mask = [True] * n
    else:
        valid_mask = [bool(x) for x in has_face_mask]
        if len(valid_mask) != n:
            raise ValueError("has_face_mask length mismatch")

    valid_indices = [i for i in range(n) if valid_mask[i]]
    by_bin: Dict[str, List[int]] = {bname: [] for bname, _, _ in UTK_STRANGER_BINS}
    for idx in valid_indices:
        age = int(records[idx]["age"])
        for bname, lo, hi in UTK_STRANGER_BINS:
            if lo <= age <= hi:
                by_bin[bname].append(idx)
                break

    rng = np.random.default_rng(seed)
    strangers_by_bin: Dict[str, List[int]] = {}
    stranger_set: Set[int] = set()
    for bname, _, _ in UTK_STRANGER_BINS:
        pool = np.array(by_bin[bname], dtype=np.int64)
        if pool.size < per_bin:
            raise GuardError(
                f"UTKFace age bin '{bname}' has only {pool.size} detected images (< {per_bin} required)"
            )
        chosen = rng.choice(pool, size=per_bin, replace=False)
        chosen_list = sorted(int(x) for x in chosen.tolist())
        strangers_by_bin[bname] = chosen_list
        stranger_set.update(chosen_list)

    distractors = [idx for idx in valid_indices if idx not in stranger_set]
    rng_dist = np.random.default_rng(seed + 1)
    dist_perm = rng_dist.permutation(len(distractors))
    distractors_shuffled = [distractors[int(p)] for p in dist_perm]

    # Strict disjointness guard on both indices and normalized file paths
    str_paths = {_norm_key(records[i]["path"]) for i in stranger_set}
    dist_paths = {_norm_key(records[i]["path"]) for i in distractors_shuffled}
    if str_paths & dist_paths:
        raise GuardError("Path overlap between UTKFace held-out strangers and distractors")

    return {
        "strangers_by_bin": strangers_by_bin,
        "all_strangers": sorted(stranger_set),
        "distractors": distractors_shuffled,
        "counts": {
            "total_records": n,
            "detected_records": len(valid_indices),
            "strangers_total": len(stranger_set),
            "strangers_by_bin": {k: len(v) for k, v in strangers_by_bin.items()},
            "distractors_available": len(distractors_shuffled),
        },
    }


# ---------------------------------------------------------------------------
# 2,814-ID Two-Case Gallery Spec (Self-Contained)
# ---------------------------------------------------------------------------


def build_twocase_2814_spec() -> Dict[str, Any]:
    """
    Constructs the deduplicated 2,814-ID Two-Case gallery/probe specification
    from FG-NET, ECAF, CAF, AgeDB, and CALFW (excluding LAG cohort, CACD, and
    LFW-contaminated non-mates), without relying on scratch files.
    """
    cohort_ids = load_lag_cohort_identities()
    cacd_ids, _ = load_cacd_finetune_identities()
    calfw_pairs, _ = load_calfw_official(root=DEFAULT_CALFW_ROOT)
    fgnet_gal, fgnet_probes = load_fgnet_gallery(root=DEFAULT_FGNET_ROOT)
    ecaf_identities = parse_ecaf_images(root=DEFAULT_ECAF_ROOT)
    caf_identities = parse_caf_images(root=DEFAULT_CAF_ROOT)
    agedb_identities, _ = parse_agedb_images(DEFAULT_AGEDB_IMAGES_DIR)

    base_plan = build_unified_5dataset_plan(
        cohort_ids=cohort_ids,
        cacd_ids=cacd_ids,
        calfw_pairs=calfw_pairs,
        fgnet_gallery_by_id=fgnet_gal,
        fgnet_probes=fgnet_probes,
        ecaf_identities=ecaf_identities,
        caf_identities=caf_identities,
        agedb_identities=agedb_identities,
    )

    cohort_norm = {normalize_identity(x) for x in cohort_ids if normalize_identity(x)}
    cacd_norm = {normalize_identity(x) for x in cacd_ids if normalize_identity(x)}
    # Also load LFW contaminated non-mates from calibrate_thresholds
    from calibrate_thresholds import LFW_CONTAMINATED_NONMATES

    lfw_norm = {normalize_identity(x) for x in LFW_CONTAMINATED_NONMATES if normalize_identity(x)}
    global_excl = cohort_norm | cacd_norm | lfw_norm

    fg_all: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for sid, items in fgnet_gal.items():
        base_sid = sid[6:] if str(sid).startswith("fgnet_") else str(sid)
        fg_all[f"fgnet_{base_sid}"].extend((int(a), p) for a, p in items)
    for pr in fgnet_probes:
        raw_sid = str(pr["subject_id"])
        base_sid = raw_sid[6:] if raw_sid.startswith("fgnet_") else raw_sid
        fg_all[f"fgnet_{base_sid}"].append((int(pr["age"]), pr["path"]))
    fg_clean = {
        k: sorted(set(v)) for k, v in fg_all.items() if k not in global_excl and normalize_identity(k) not in global_excl
    }

    ecaf_by_norm: Dict[str, Dict[str, List[Tuple[int, str]]]] = {}
    for raw_k, info in ecaf_identities.items():
        nk = normalize_identity(raw_k)
        if not nk or nk in global_excl:
            continue
        dst = ecaf_by_norm.setdefault(nk, {"child": [], "adult": []})
        dst["child"].extend(info.get("child", []))
        dst["adult"].extend(info.get("adult", []))

    caf_by_norm: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for raw_k, info in caf_identities.items():
        nk = normalize_identity(raw_k)
        if not nk or nk in global_excl:
            continue
        caf_by_norm[nk].extend((int(a), p) for a, p in info.get("photos", []))
    caf_clean = {k: sorted(set(v)) for k, v in caf_by_norm.items()}

    agedb_by_norm: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for raw_k, items in agedb_identities.items():
        nk = normalize_identity(raw_k)
        if not nk or nk in global_excl:
            continue
        for item in items:
            agedb_by_norm[nk].append((int(item[0]), item[1]))
    agedb_clean = {k: sorted(set(v)) for k, v in agedb_by_norm.items()}

    cal_gal = {
        sid: list(items)
        for sid, items in base_plan["gallery_by_id"].items()
        if base_plan["dataset_by_id"][sid] == "calfw"
    }
    cal_pr = [pr for pr in base_plan["mated_probes"] if pr["dataset"] == "calfw"]

    c2_gal: Dict[str, List[Tuple[Optional[int], str]]] = {}
    c2_probes: List[Dict[str, Any]] = []
    c2_ds: Dict[str, str] = {}
    seen: Set[str] = set()

    def _register(sid: str, photos: List[Tuple[int, str]], ds_tag: str) -> None:
        if len(photos) < 2:
            return
        u15 = [(a, p) for a, p in photos if a < 15]
        o15 = [(a, p) for a, p in photos if a >= 15]

        if u15 and o15:
            max_u15 = max(a for a, _ in u15)
            long_p = [(a, p) for a, p in o15 if (a - max_u15) >= 10]
            c2_gal[sid] = u15
            c2_ds[sid] = ds_tag
            for a, p in long_p:
                c2_probes.append(
                    {"subject_id": sid, "path": p, "bucket": "long_child_to_adult", "ds": ds_tag, "age": a}
                )
        elif not u15 and (photos[-1][0] - photos[0][0]) >= 15:
            pr_sel = photos[-2:]
            young = [(a, p) for a, p in photos[:-2] if a <= pr_sel[0][0] - 15]
            if not young:
                young = [photos[0]]
                pr_sel = [p for p in photos[1:] if (p[0] - young[0][0]) >= 15][-2:]
            if young and pr_sel:
                c2_gal[sid] = young
                c2_ds[sid] = ds_tag
                for a, p in pr_sel:
                    c2_probes.append(
                        {"subject_id": sid, "path": p, "bucket": "long_adult_to_adult", "ds": ds_tag, "age": a}
                    )
        else:
            c2_gal[sid] = photos[:2]
            c2_ds[sid] = ds_tag

    for sid in sorted(fg_clean):
        nk = normalize_identity(sid)
        if sid in seen or nk in seen:
            continue
        photos = fg_clean[sid]
        if len(photos) < 2:
            continue
        seen.add(sid)
        seen.add(nk)
        _register(sid, photos, "fgnet")

    for nk in sorted(ecaf_by_norm):
        if nk in seen:
            continue
        ch = sorted(ecaf_by_norm[nk]["child"], key=lambda x: (x[0], x[1]))
        ad = sorted(ecaf_by_norm[nk]["adult"], key=lambda x: (x[0], x[1]))
        if not ch or not ad:
            continue
        seen.add(nk)
        c2_gal[nk] = [(None, fp) for _, fp in ch]
        c2_ds[nk] = "ecaf"
        for _, fp in ad:
            c2_probes.append({"subject_id": nk, "path": fp, "bucket": "long_child_to_adult", "ds": "ecaf", "age": None})

    for nk in sorted(caf_clean):
        if nk in seen:
            continue
        photos = caf_clean[nk]
        if len(photos) < 2:
            continue
        seen.add(nk)
        _register(nk, photos, "caf")

    for nk in sorted(agedb_clean):
        if nk in seen:
            continue
        photos = agedb_clean[nk]
        if len(photos) < 2:
            continue
        seen.add(nk)
        _register(nk, photos, "agedb")

    for sid, items in cal_gal.items():
        nk = normalize_identity(sid)
        if sid in seen or nk in seen or not items:
            continue
        seen.add(sid)
        seen.add(nk)
        c2_gal[sid] = items
        c2_ds[sid] = "calfw"
    for pr in cal_pr:
        if pr["subject_id"] in c2_gal:
            c2_probes.append(
                {"subject_id": pr["subject_id"], "path": pr["path"], "bucket": "long_adult_to_adult", "ds": "calfw", "age": None}
            )

    # Annotate child age bins
    c2_max_child_age: Dict[str, Optional[int]] = {}
    for sid, items in c2_gal.items():
        ds = c2_ds[sid]
        if ds in ("ecaf", "calfw"):
            c2_max_child_age[sid] = None
        else:
            ages = [int(a) for a, _ in items if a is not None]
            c2_max_child_age[sid] = max(ages) if ages else None

    for pr in c2_probes:
        if pr["bucket"] == "long_child_to_adult":
            if pr["ds"] == "ecaf":
                pr["age_bin"] = "unknown/ECAF"
            else:
                mx = c2_max_child_age.get(pr["subject_id"])
                if mx is None:
                    pr["age_bin"] = "unknown/ECAF"
                elif mx <= 4:
                    pr["age_bin"] = "0-4y"
                elif mx <= 9:
                    pr["age_bin"] = "5-9y"
                else:
                    pr["age_bin"] = "10-14y"

    all_paths = sorted(
        {p for items in c2_gal.values() for _, p in items}
        | {pr["path"] for pr in c2_probes}
        | {pr["path"] for pr in base_plan["stranger_probes"]}
    )

    return {
        "c2_gal": c2_gal,
        "c2_probes": c2_probes,
        "c2_ds": c2_ds,
        "calfw_stranger_probes": list(base_plan["stranger_probes"]),
        "all_paths": all_paths,
    }


# ---------------------------------------------------------------------------
# Vectorized Production v3 Scorer (Exact Match to FaceStore._search_calibrated_v3)
# ---------------------------------------------------------------------------


def _compute_weighted_centroid(vecs: np.ndarray, ages: Sequence[Optional[int]], quals: Sequence[float]) -> np.ndarray:
    if len(vecs) == 1:
        return _norm_vec(vecs[0])
    weights = np.empty(len(vecs), dtype=np.float32)
    for i, (age_i, qual_i) in enumerate(zip(ages, quals)):
        qc = _clamp_q(qual_i)
        if age_i is None:
            w_age = 1.0
        else:
            af = float(age_i)
            nearby = sum(1 for j, aj in enumerate(ages) if j != i and aj is not None and abs(float(aj) - af) <= 2.0)
            w_age = 1.0 / (1.0 + nearby)
        weights[i] = qc * w_age
    return _norm_vec(np.sum(vecs * weights[:, None], axis=0))


def build_v3_gallery_state(
    gallery_persons: Sequence[Dict[str, Any]],
    bundle: CalibrationBundle,
) -> Dict[str, Any]:
    """
    Builds vectorized v3 gallery state matching `FaceStore._ensure_v3_state()` exactly.

    Each item in `gallery_persons`:
        {
            "subject_id": str,
            "photos": [{"embedding": (1024,), "age": Optional[int], "quality": float,
                        "est_age": Optional[float], "peri_vec": Optional[(1024,)]}, ...]
        }
    """
    v3 = bundle.crossage_v3
    if v3 is None:
        raise ValueError("CalibrationBundle must have crossage_v3 for v3 gallery scoring")

    dim_a = v3.dim_a
    dim_b = v3.dim_b
    total_dim = v3.total_dim

    raw_rows: List[np.ndarray] = []
    f_pid_list: List[int] = []
    f_quals_list: List[float] = []
    person_slices: List[Tuple[int, int, List[Optional[int]], List[Optional[float]], List[Optional[np.ndarray]]]] = []
    sids: List[str] = []

    for rec in gallery_persons:
        photos = [ph for ph in rec["photos"] if _is_valid_vec(ph.get("embedding"))]
        if not photos:
            continue
        p_idx = len(sids)
        sids.append(str(rec["subject_id"]))
        start = len(raw_rows)
        ages_p: List[Optional[int]] = []
        est_ages_p: List[Optional[float]] = []
        peris_p: List[Optional[np.ndarray]] = []
        for ph in photos:
            raw_rows.append(_norm_vec(ph["embedding"]))
            f_pid_list.append(p_idx)
            f_quals_list.append(_clamp_q(ph.get("quality", 1.0)))
            ages_p.append(ph.get("age"))
            ea = ph.get("est_age")
            est_ages_p.append(float(ea) if (ea is not None and np.isfinite(float(ea))) else None)
            pv = ph.get("peri_vec")
            peris_p.append(_norm_vec(pv) if _is_valid_vec(pv) else None)
        person_slices.append((start, len(raw_rows), ages_p, est_ages_p, peris_p))

    n_gal = len(sids)
    if n_gal == 0:
        raise ValueError("build_v3_gallery_state received zero valid gallery persons")

    raw_vecs = np.stack(raw_rows).astype(np.float32)
    f_pid_idx = np.array(f_pid_list, dtype=np.int64)
    f_quals = np.array(f_quals_list, dtype=np.float32)

    fb_a = v3.tf_a.apply(raw_vecs[:, :dim_a])
    fb_b = v3.tf_b.apply(raw_vecs[:, dim_a:])
    f_cl = bundle.apply_subspace(raw_vecs)

    cent_a = np.empty((n_gal, dim_a), dtype=np.float32)
    cent_b = np.empty((n_gal, dim_b), dtype=np.float32)
    cent_cl = np.empty((n_gal, total_dim), dtype=np.float32)
    cent_peri = np.zeros((n_gal, total_dim), dtype=np.float32)
    has_peri = np.zeros(n_gal, dtype=bool)
    c_quals = np.empty(n_gal, dtype=np.float32)
    gal_raw_emb = np.empty((n_gal, total_dim), dtype=np.float32)
    gal_est_age = np.empty(n_gal, dtype=np.float64)
    known_age_min = np.full(n_gal, np.nan, dtype=np.float64)

    all_peri_vecs: List[np.ndarray] = []
    peri_map_spans: List[Tuple[int, int, List[Optional[int]], List[float]]] = []

    for p_idx, (s_i, e_i, ages_p, est_ages_p, peris_p) in enumerate(person_slices):
        p_quals = [float(f_quals[j]) for j in range(s_i, e_i)]
        cent_a[p_idx] = _compute_weighted_centroid(fb_a[s_i:e_i], ages_p, p_quals)
        cent_b[p_idx] = _compute_weighted_centroid(fb_b[s_i:e_i], ages_p, p_quals)
        cent_cl[p_idx] = _compute_weighted_centroid(f_cl[s_i:e_i], ages_p, p_quals)
        c_quals[p_idx] = max(p_quals)
        gal_raw_emb[p_idx] = _norm_vec(np.mean(raw_vecs[s_i:e_i], axis=0))

        finite_ea = [x for x in est_ages_p if x is not None]
        gal_est_age[p_idx] = float(np.mean(finite_ea)) if finite_ea else np.nan
        kn_a = [float(a) for a in ages_p if a is not None]
        if kn_a:
            known_age_min[p_idx] = min(kn_a)

        p_start = len(all_peri_vecs)
        p_ages_v: List[Optional[int]] = []
        p_quals_v: List[float] = []
        for local_j, pv in enumerate(peris_p):
            if pv is not None:
                all_peri_vecs.append(pv)
                p_ages_v.append(ages_p[local_j])
                p_quals_v.append(p_quals[local_j])
        peri_map_spans.append((p_start, len(all_peri_vecs), p_ages_v, p_quals_v))

    if all_peri_vecs:
        vp_all = project_subspace(np.stack(all_peri_vecs).astype(np.float32), v3.peri_proj_basis)
        for p_idx, (ps, pe, p_ages_v, p_quals_v) in enumerate(peri_map_spans):
            if pe > ps:
                cent_peri[p_idx] = _compute_weighted_centroid(vp_all[ps:pe], p_ages_v, p_quals_v)
                has_peri[p_idx] = True

    p_vis = v3.child_detector.predict_prob(gal_raw_emb, gal_est_age)
    has_kn = np.isfinite(known_age_min)
    p_child_gal = np.where(has_kn, np.where(known_age_min < 15.0, 1.0, 0.0), p_vis)

    ca_mu, ca_sig = v3.asnorm_a.enroll_stats(cent_a)
    fa_mu, fa_sig = v3.asnorm_a.enroll_stats(fb_a)
    cb_mu, cb_sig = v3.asnorm_b.enroll_stats(cent_b)
    fb_mu, fb_sig = v3.asnorm_b.enroll_stats(fb_b)
    ccl_mu, ccl_sig = bundle.asnorm.enroll_stats(cent_cl)
    fcl_mu, fcl_sig = bundle.asnorm.enroll_stats(f_cl)

    peri_mu = np.zeros(n_gal, dtype=np.float32)
    peri_sig = np.ones(n_gal, dtype=np.float32)
    if np.any(has_peri):
        pm, ps = v3.peri_asnorm.enroll_stats(cent_peri[has_peri])
        peri_mu[has_peri] = pm
        peri_sig[has_peri] = ps

    return {
        "n_gal": n_gal,
        "n_photos": int(raw_vecs.shape[0]),
        "sids": sids,
        "sid_to_idx": {s: i for i, s in enumerate(sids)},
        "f_pid_idx": f_pid_idx,
        "f_quals": f_quals,
        "c_quals": c_quals,
        "cent_a": cent_a,
        "cent_b": cent_b,
        "cent_cl": cent_cl,
        "fb_a": fb_a,
        "fb_b": fb_b,
        "f_cl": f_cl,
        "cent_peri": cent_peri,
        "has_peri": has_peri,
        "p_child_gal": p_child_gal,
        "ca_mu": ca_mu,
        "ca_sig": ca_sig,
        "fa_mu": fa_mu,
        "fa_sig": fa_sig,
        "cb_mu": cb_mu,
        "cb_sig": cb_sig,
        "fb_mu": fb_mu,
        "fb_sig": fb_sig,
        "ccl_mu": ccl_mu,
        "ccl_sig": ccl_sig,
        "fcl_mu": fcl_mu,
        "fcl_sig": fcl_sig,
        "peri_mu": peri_mu,
        "peri_sig": peri_sig,
    }


def _weighted_asnorm_matrix(
    raw_sims: np.ndarray,
    probe_mu: np.ndarray,
    probe_sig: np.ndarray,
    cand_mu: np.ndarray,
    cand_sig: np.ndarray,
    alpha_e: float,
    std_floor: float,
) -> np.ndarray:
    z_p = (raw_sims - probe_mu[:, None]) / np.maximum(probe_sig[:, None], std_floor)
    z_c = (raw_sims - cand_mu[None, :]) / np.maximum(cand_sig[None, :], std_floor)
    return ((1.0 - alpha_e) * z_p + alpha_e * z_c).astype(np.float64)


def _batch_probe_stats(scorer: Any, q_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    qn = _norm_rows(q_mat)
    sims = qn @ scorer.cohort_vecs.T
    k_eff = scorer.top_k
    top = np.partition(sims, -k_eff, axis=1)[:, -k_eff:] if k_eff < scorer.m else sims
    mu = np.mean(top, axis=1, dtype=np.float64)
    sig = np.maximum(np.std(top, axis=1, dtype=np.float64), scorer.std_floor)
    return mu, sig


def score_v3_queries_batched(
    q_embs: np.ndarray,
    q_quals: np.ndarray,
    q_est_ages: np.ndarray,
    q_peris: Optional[np.ndarray],
    gal_state: Dict[str, Any],
    bundle: CalibrationBundle,
    batch_size: int = 32,
    collect_top_k: int = 50,
    target_indices: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Vectorized batch scorer matching `FaceStore._search_calibrated_v3()` exactly.

    Instead of returning a giant `(n_q, n_gal)` matrix at N=156K, computes per-query:
      - `max_scores`: (n_q,) float64
      - `top_indices`: (n_q, K) int64 sorted descending by LLR
      - `top_scores`: (n_q, K) float64
      - `target_ranks`: (n_q,) int64 (1-based rank among all N, or 0 if target_indices is None)
      - `target_scores`: (n_q,) float64 (NaN if target_indices is None)
    """
    v3 = bundle.crossage_v3
    assert v3 is not None
    n_q = int(q_embs.shape[0])
    n_gal = int(gal_state["n_gal"])
    n_f = int(gal_state["f_cl"].shape[0])
    k_ret = min(int(collect_top_k), n_gal)

    q_norm = _norm_rows(q_embs)
    qa_t = v3.tf_a.apply(q_norm[:, : v3.dim_a])
    qb_t = v3.tf_b.apply(q_norm[:, v3.dim_a :])
    qcl_t = bundle.apply_subspace(q_norm)
    p_cq = v3.child_detector.predict_prob(q_norm, q_est_ages)
    q_probe = np.where(np.isfinite(q_quals), np.clip(q_quals, 0.25, 1.0), 1.0).astype(np.float64)

    mu_pa, sig_pa = _batch_probe_stats(v3.asnorm_a, qa_t)
    mu_pb, sig_pb = _batch_probe_stats(v3.asnorm_b, qb_t)
    mu_pcl, sig_pcl = _batch_probe_stats(bundle.asnorm, qcl_t)

    has_peri_gal = bool(np.any(gal_state["has_peri"]))
    qp_t_all = None
    mu_pp = sig_pp = None
    if v3.w_peri > 0.0 and q_peris is not None and has_peri_gal:
        qp_norm = _norm_rows(q_peris)
        qp_t_all = project_subspace(qp_norm, v3.peri_proj_basis)
        mu_pp, sig_pp = _batch_probe_stats(v3.peri_asnorm, qp_t_all)

    cq = gal_state["c_quals"].astype(np.float64)
    fq = gal_state["f_quals"].astype(np.float64)
    f_pid_idx = gal_state["f_pid_idx"]
    p_cg = gal_state["p_child_gal"]

    max_scores = np.empty(n_q, dtype=np.float64)
    top_indices = np.empty((n_q, k_ret), dtype=np.int64)
    top_scores = np.empty((n_q, k_ret), dtype=np.float64)
    target_ranks = np.zeros(n_q, dtype=np.int64)
    target_scores = np.full(n_q, np.nan, dtype=np.float64)

    for s in range(0, n_q, batch_size):
        e = min(s + batch_size, n_q)
        bs = e - s
        qqb = q_probe[s:e]
        qmc = np.minimum(qqb[:, None], cq[None, :]).ravel()
        qmf = np.minimum(qqb[:, None], fq[None, :]).ravel()

        rca = (qa_t[s:e] @ gal_state["cent_a"].T).astype(np.float64)
        rfa = (qa_t[s:e] @ gal_state["fb_a"].T).astype(np.float64)
        zca = _weighted_asnorm_matrix(
            rca, mu_pa[s:e], sig_pa[s:e], gal_state["ca_mu"], gal_state["ca_sig"], v3.asnorm_a.alpha_e, v3.asnorm_a.std_floor
        )
        zfa = _weighted_asnorm_matrix(
            rfa, mu_pa[s:e], sig_pa[s:e], gal_state["fa_mu"], gal_state["fa_sig"], v3.asnorm_a.alpha_e, v3.asnorm_a.std_floor
        )

        rcb = (qb_t[s:e] @ gal_state["cent_b"].T).astype(np.float64)
        rfb = (qb_t[s:e] @ gal_state["fb_b"].T).astype(np.float64)
        zcb = _weighted_asnorm_matrix(
            rcb, mu_pb[s:e], sig_pb[s:e], gal_state["cb_mu"], gal_state["cb_sig"], v3.asnorm_b.alpha_e, v3.asnorm_b.std_floor
        )
        zfb = _weighted_asnorm_matrix(
            rfb, mu_pb[s:e], sig_pb[s:e], gal_state["fb_mu"], gal_state["fb_sig"], v3.asnorm_b.alpha_e, v3.asnorm_b.std_floor
        )

        llr_c_x = v3.bosaris.predict_llr([zca.ravel(), zcb.ravel()], [rca.ravel(), rcb.ravel()], q_min=qmc).reshape(bs, n_gal)
        llr_f_x = v3.bosaris.predict_llr([zfa.ravel(), zfb.ravel()], [rfa.ravel(), rfb.ravel()], q_min=qmf).reshape(bs, n_f)

        rccl = (qcl_t[s:e] @ gal_state["cent_cl"].T).astype(np.float64)
        rfcl = (qcl_t[s:e] @ gal_state["f_cl"].T).astype(np.float64)
        zccl = _weighted_asnorm_matrix(
            rccl, mu_pcl[s:e], sig_pcl[s:e], gal_state["ccl_mu"], gal_state["ccl_sig"], 0.5, bundle.asnorm.std_floor
        )
        zfcl = _weighted_asnorm_matrix(
            rfcl, mu_pcl[s:e], sig_pcl[s:e], gal_state["fcl_mu"], gal_state["fcl_sig"], 0.5, bundle.asnorm.std_floor
        )
        llr_c_cl = bundle.qmf.predict_llr(zccl.ravel(), rccl.ravel(), q_min=qmc, age_gap=None).reshape(bs, n_gal)
        llr_f_cl = bundle.qmf.predict_llr(zfcl.ravel(), rfcl.ravel(), q_min=qmf, age_gap=None).reshape(bs, n_f)

        S_x = np.empty((bs, n_gal), dtype=np.float64)
        S_c = np.empty((bs, n_gal), dtype=np.float64)
        for ri in range(bs):
            S_x[ri] = pool_mean_lse(llr_c_x[ri], llr_f_x[ri], f_pid_idx, n_gal, beta=v3.lse_beta, alpha=v3.lse_alpha)
            S_c[ri] = pool_mean_lse(llr_c_cl[ri], llr_f_cl[ri], f_pid_idx, n_gal, beta=v3.lse_beta, alpha=v3.lse_alpha)

        px = v3.compute_px(p_cq[s:e][:, None], p_cg[None, :])
        S = (1.0 - px) * S_c + px * S_x
        if v3.gap_gamma > 0.0:
            S = S + v3.gap_gamma * np.maximum(0.0, S - v3.s0_nonmate) * px

        if qp_t_all is not None:
            kk = min(v3.peri_top_k, n_gal)
            for ri in range(bs):
                q_idx = s + ri
                if not _is_valid_vec(q_peris[q_idx]):
                    continue
                row = S[ri]
                cols = np.argpartition(row, -kk)[-kk:]
                valid_cols = cols[gal_state["has_peri"][cols]]
                if valid_cols.size > 0:
                    raw_p = (gal_state["cent_peri"][valid_cols] @ qp_t_all[q_idx]).astype(np.float64)
                    zp_sub = v3.peri_asnorm.score_batch(
                        qp_t_all[q_idx],
                        cand_mu=gal_state["peri_mu"][valid_cols],
                        cand_sigma=gal_state["peri_sig"][valid_cols],
                        raw_sims=raw_p,
                        probe_stats=(float(mu_pp[q_idx]), float(sig_pp[q_idx])),
                    )
                    delta = v3.w_peri * px[ri, valid_cols] * (zp_sub - float(np.median(zp_sub)))
                    mask_out = np.ones(n_gal, dtype=bool)
                    mask_out[cols] = False
                    floor_top = float(np.max(row[mask_out])) + 1e-4 if np.any(mask_out) else -1e9
                    row[valid_cols] = np.maximum(row[valid_cols] + delta, floor_top)

        for ri in range(bs):
            q_idx = s + ri
            row = S[ri]
            if k_ret < n_gal:
                cand_cols = np.argpartition(row, -k_ret)[-k_ret:]
                cand_cols = cand_cols[np.argsort(row[cand_cols])[::-1]]
            else:
                cand_cols = np.argsort(row)[::-1]
            top_indices[q_idx] = cand_cols
            top_scores[q_idx] = row[cand_cols]
            max_scores[q_idx] = float(row[cand_cols[0]])
            if target_indices is not None:
                tgt = int(target_indices[q_idx])
                tsc = float(row[tgt])
                target_scores[q_idx] = tsc
                # Exact 1-based rank (matches argsort descending when no ties; ties counted conservatively)
                target_ranks[q_idx] = int(np.sum(row > tsc)) + 1

    return {
        "max_scores": max_scores,
        "top_indices": top_indices,
        "top_scores": top_scores,
        "target_ranks": target_ranks,
        "target_scores": target_scores,
    }


def _populate_facestore(
    gallery_persons: Sequence[Dict[str, Any]],
    bundle: CalibrationBundle,
    model_name: str = "aimids_crossage",
) -> Tuple[FaceStore, Dict[str, int]]:
    store = FaceStore(":memory:")
    store.set_calibration_bundle(model_name, bundle)
    sid_to_pid: Dict[str, int] = {}
    for rec in gallery_persons:
        photos = [ph for ph in rec["photos"] if _is_valid_vec(ph.get("embedding"))]
        if not photos:
            continue
        sid = str(rec["subject_id"])
        pid = store.add_person(sid)
        sid_to_pid[sid] = pid
        for ph in photos:
            pv = ph.get("peri_vec")
            store.add_photo(
                pid,
                _norm_vec(ph["embedding"]),
                photo_path=ph.get("path"),
                age=ph.get("age"),
                model=model_name,
                quality=_clamp_q(ph.get("quality", 1.0)),
                est_age=ph.get("est_age"),
                peri_vec=_norm_vec(pv) if _is_valid_vec(pv) else None,
                est_gender=ph.get("est_gender"),
            )
    return store, sid_to_pid


def benchmark_facestore_latency_and_parity(
    gallery_persons: Sequence[Dict[str, Any]],
    probes: Sequence[Dict[str, Any]],
    bundle: CalibrationBundle,
    vec_scores: Dict[str, Any],
    gal_sids: Sequence[str],
    latency_n: int = 100,
    parity_n: int = 20,
) -> Dict[str, Any]:
    """
    Populates a real `FaceStore(":memory:")` with `gallery_persons` and measures:
      - Actual single-query `FaceStore.search()` CPU latency (median, mean, p95 ms/query)
      - Exact numerical parity (`max |store_llr - vec_llr|`) against `score_v3_queries_batched()`
    """
    store, sid_to_pid = _populate_facestore(gallery_persons, bundle)
    pid_to_sid = {pid: sid for sid, pid in sid_to_pid.items()}

    n_bench = min(int(latency_n), len(probes))
    lat_ms: List[float] = []
    max_llr_diff = 0.0
    tier_mismatches = 0
    rank1_mismatches = 0

    # Warm-up 1 call so lazy `_ensure_v3_state` build time is excluded from steady-state query latency
    if n_bench > 0:
        p0 = probes[0]
        _ = store.search(
            p0["embedding"],
            k=10,
            model="aimids_crossage",
            probe_quality=p0.get("quality", 1.0),
            probe_est_age=p0.get("est_age"),
            probe_peri_vec=p0.get("peri_vec"),
        )

    for i in range(n_bench):
        pr = probes[i]
        t0 = time.perf_counter()
        hits = store.search(
            pr["embedding"],
            k=10,
            model="aimids_crossage",
            probe_quality=pr.get("quality", 1.0),
            probe_est_age=pr.get("est_age"),
            probe_peri_vec=pr.get("peri_vec"),
        )
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        if i < parity_n and hits:
            top1_sid_store = pid_to_sid[hits[0]["person_id"]]
            top1_sid_vec = gal_sids[int(vec_scores["top_indices"][i, 0])]
            if top1_sid_store != top1_sid_vec:
                rank1_mismatches += 1
            diff = abs(float(hits[0]["calibrated_llr"]) - float(vec_scores["top_scores"][i, 0]))
            max_llr_diff = max(max_llr_diff, diff)
            exp_tier = bundle.openset.classify(float(vec_scores["top_scores"][i, 0]), len(gal_sids))
            if hits[0]["tier"] != exp_tier:
                tier_mismatches += 1

    arr = np.array(lat_ms, dtype=np.float64) if lat_ms else np.array([0.0], dtype=np.float64)
    return {
        "n_queries": n_bench,
        "parity_checked": min(int(parity_n), n_bench),
        "cpu_ms_median": round(float(np.median(arr)), 3),
        "cpu_ms_mean": round(float(np.mean(arr)), 3),
        "cpu_ms_p95": round(float(np.percentile(arr, 95)), 3),
        "max_llr_diff": round(float(max_llr_diff), 6),
        "rank1_mismatches": rank1_mismatches,
        "tier_mismatches": tier_mismatches,
    }


# ---------------------------------------------------------------------------
# Requirement (2) & (3): Scaling Curve + Age-Stratified Stranger FPIR
# ---------------------------------------------------------------------------


def _compute_retrieval_metrics(
    ranks: np.ndarray,
    tgt_scores: np.ndarray,
    tau_strong: float,
    tau_possible: float,
    ks: Sequence[int] = (1, 5, 10, 20, 50),
) -> Dict[str, Any]:
    n = int(ranks.size)
    if n == 0:
        out: Dict[str, Any] = {"n": 0}
        for k in ks:
            out[f"r{k}"] = 0.0
        out["strong_recall"] = 0.0
        out["possible_recall"] = 0.0
        out["r1_strong"] = 0.0
        return out

    out = {"n": n}
    for k in ks:
        out[f"r{k}"] = round(float(np.mean(ranks <= k)) * 100.0, 2)
    out["strong_recall"] = round(float(np.mean((ranks <= 10) & (tgt_scores >= tau_strong))) * 100.0, 2)
    out["possible_recall"] = round(float(np.mean((ranks <= 10) & (tgt_scores >= tau_possible))) * 100.0, 2)
    out["r1_strong"] = round(float(np.mean((ranks == 1) & (tgt_scores >= tau_strong))) * 100.0, 2)
    return out


def _compute_fpir_metrics(
    max_scores: np.ndarray,
    tau_strong: float,
    tau_possible: float,
) -> Dict[str, Any]:
    n = int(max_scores.size)
    if n == 0:
        return {"n": 0, "strong_fpir_pct": 0.0, "possible_plus_fpir_pct": 0.0}
    n_strong = int(np.sum(max_scores >= tau_strong))
    n_poss = int(np.sum(max_scores >= tau_possible))
    s_rate = float(n_strong) / float(n)
    p_rate = float(n_poss) / float(n)
    s_lo, s_hi = wilson_ci(n_strong, n)
    p_lo, p_hi = wilson_ci(n_poss, n)
    return {
        "n": n,
        "strong_count": n_strong,
        "strong_fpir_pct": round(s_rate * 100.0, 2),
        "strong_ci95": [round(s_lo * 100.0, 2), round(s_hi * 100.0, 2)],
        "possible_plus_count": n_poss,
        "possible_plus_fpir_pct": round(p_rate * 100.0, 2),
        "possible_plus_ci95": [round(p_lo * 100.0, 2), round(p_hi * 100.0, 2)],
        "mean_max_llr": round(float(np.mean(max_scores)), 4),
        "p95_max_llr": round(float(np.percentile(max_scores, 95)), 4),
        "p99_max_llr": round(float(np.percentile(max_scores, 99)), 4),
        "max_max_llr": round(float(np.max(max_scores)), 4),
    }


def _subsample_twocase_ids(
    base_sids: Sequence[str],
    c2_ds: Dict[str, str],
    c2_probes: Sequence[Dict[str, Any]],
    target_n: int = 1000,
    seed: int = 42,
) -> Set[str]:
    """Stratified deterministic subsample of `target_n` IDs from the 2,814-ID Two-Case gallery."""
    if target_n >= len(base_sids):
        return set(base_sids)

    by_stratum: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    probe_buckets_by_sid: Dict[str, Set[str]] = defaultdict(set)
    for pr in c2_probes:
        probe_buckets_by_sid[pr["subject_id"]].add(pr["bucket"])

    for sid in sorted(base_sids):
        ds = c2_ds.get(sid, "other")
        pb = probe_buckets_by_sid.get(sid, set())
        b_tag = "child" if "long_child_to_adult" in pb else ("adult" if "long_adult_to_adult" in pb else "dist")
        by_stratum[(ds, b_tag)].append(sid)

    rng = np.random.default_rng(seed)
    total = len(base_sids)
    selected: Set[str] = set()
    remainders: List[str] = []

    for key in sorted(by_stratum):
        pool = list(by_stratum[key])
        rng.shuffle(pool)
        quota = int(np.floor(target_n * len(pool) / float(total)))
        selected.update(pool[:quota])
        remainders.extend(pool[quota:])

    if len(selected) < target_n:
        rng.shuffle(remainders)
        need = target_n - len(selected)
        selected.update(remainders[:need])
    return selected


def run_scaling_and_stranger_eval(
    twocase_persons: Sequence[Dict[str, Any]],
    twocase_probes: Sequence[Dict[str, Any]],
    c2_ds: Dict[str, str],
    utk_distractor_persons: Sequence[Dict[str, Any]],
    utk_strangers_by_bin: Dict[str, List[Dict[str, Any]]],
    calfw_strangers: Sequence[Dict[str, Any]],
    bundle: CalibrationBundle,
    scaling_ns: Sequence[int] = SCALING_NS,
    topup_persons: Optional[Sequence[Dict[str, Any]]] = None,
    latency_n: int = 100,
    parity_n: int = 20,
    batch_size: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Runs Requirements (2) Gallery-Size Scaling Curve and (3) Age-Stratified Stranger FPIR
    from N=1K up to N=25K using the production v3 CalibrationBundle.
    """
    base_sids = [str(p["subject_id"]) for p in twocase_persons]
    n_base = len(base_sids)
    subset_1k_sids = _subsample_twocase_ids(base_sids, c2_ds, twocase_probes, target_n=min(1000, n_base), seed=seed)

    # Pre-stack stranger probe arrays
    stranger_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    all_utk_embs, all_utk_quals, all_utk_ea, all_utk_peri = [], [], [], []
    for bname, plist in utk_strangers_by_bin.items():
        embs = np.stack([_norm_vec(p["embedding"]) for p in plist]).astype(np.float32)
        quals = np.array([_clamp_q(p.get("quality", 1.0)) for p in plist], dtype=np.float32)
        eas = np.array([p.get("est_age", np.nan) if p.get("est_age") is not None else np.nan for p in plist], dtype=np.float32)
        peris = np.stack([_norm_vec(p["peri_vec"]) for p in plist]).astype(np.float32)
        stranger_arrays[bname] = (embs, quals, eas, peris)
        all_utk_embs.append(embs)
        all_utk_quals.append(quals)
        all_utk_ea.append(eas)
        all_utk_peri.append(peris)

    utk_all_embs = np.concatenate(all_utk_embs, axis=0)
    utk_all_quals = np.concatenate(all_utk_quals, axis=0)
    utk_all_ea = np.concatenate(all_utk_ea, axis=0)
    utk_all_peri = np.concatenate(all_utk_peri, axis=0)

    bin_slices: Dict[str, slice] = {}
    cursor = 0
    for bname in utk_strangers_by_bin:
        cnt = len(utk_strangers_by_bin[bname])
        bin_slices[bname] = slice(cursor, cursor + cnt)
        cursor += cnt

    calfw_embs = np.stack([_norm_vec(p["embedding"]) for p in calfw_strangers]).astype(np.float32) if calfw_strangers else np.empty((0, 1024), dtype=np.float32)
    calfw_quals = np.array([_clamp_q(p.get("quality", 1.0)) for p in calfw_strangers], dtype=np.float32)
    calfw_ea = np.array([p.get("est_age", np.nan) if p.get("est_age") is not None else np.nan for p in calfw_strangers], dtype=np.float32)
    calfw_peri = np.stack([_norm_vec(p["peri_vec"]) for p in calfw_strangers]).astype(np.float32) if calfw_strangers else np.empty((0, 1024), dtype=np.float32)

    scaling_results: Dict[str, Any] = {}
    stranger_results: Dict[str, Any] = {}

    for req_n in scaling_ns:
        n_target = int(req_n)
        t_n0 = time.perf_counter()
        is_base_request = (n_target == n_base) or (n_base >= 100 and n_target == 2814 and abs(n_target - n_base) <= 50)
        if n_target <= n_base:
            if is_base_request:
                gal_list = list(twocase_persons)
                topup_used = 0
            else:
                sub_ids = subset_1k_sids if n_target == 1000 else _subsample_twocase_ids(
                    base_sids, c2_ds, twocase_probes, target_n=n_target, seed=seed
                )
                gal_list = [p for p in twocase_persons if str(p["subject_id"]) in sub_ids]
                topup_used = 0
        else:
            need_dist = n_target - n_base
            avail_utk = len(utk_distractor_persons)
            if need_dist <= avail_utk:
                gal_list = list(twocase_persons) + list(utk_distractor_persons[:need_dist])
                topup_used = 0
            else:
                gal_list = list(twocase_persons) + list(utk_distractor_persons)
                rem = need_dist - avail_utk
                if topup_persons and len(topup_persons) >= rem:
                    gal_list.extend(list(topup_persons[:rem]))
                    topup_used = rem
                else:
                    topup_used = len(topup_persons) if topup_persons else 0
                    if topup_persons:
                        gal_list.extend(list(topup_persons))

        actual_n = len(gal_list)
        gal_state = build_v3_gallery_state(gal_list, bundle)
        sid_to_idx = gal_state["sid_to_idx"]

        active_probes = [pr for pr in twocase_probes if pr["subject_id"] in sid_to_idx]
        q_embs = np.stack([_norm_vec(pr["embedding"]) for pr in active_probes]).astype(np.float32)
        q_quals = np.array([_clamp_q(pr.get("quality", 1.0)) for pr in active_probes], dtype=np.float32)
        q_eas = np.array([pr.get("est_age", np.nan) if pr.get("est_age") is not None else np.nan for pr in active_probes], dtype=np.float32)
        q_peris = np.stack([_norm_vec(pr["peri_vec"]) for pr in active_probes]).astype(np.float32)
        tgt_idxs = np.array([sid_to_idx[pr["subject_id"]] for pr in active_probes], dtype=np.int64)

        mated_out = score_v3_queries_batched(
            q_embs, q_quals, q_eas, q_peris, gal_state, bundle,
            batch_size=batch_size, collect_top_k=50, target_indices=tgt_idxs,
        )
        tau_s, tau_p = bundle.openset.tier_thresholds(actual_n, alpha_strong=0.01, alpha_possible=0.08)

        buckets = np.array([pr["bucket"] for pr in active_probes])
        sids_p = np.array([pr["subject_id"] for pr in active_probes])
        in_1k_mask = np.array([sid in subset_1k_sids for sid in sids_p], dtype=bool)
        ranks = mated_out["target_ranks"]
        tscs = mated_out["target_scores"]

        lat_parity = benchmark_facestore_latency_and_parity(
            gal_list, active_probes, bundle, mated_out, gal_state["sids"],
            latency_n=latency_n, parity_n=parity_n,
        )
        if lat_parity["max_llr_diff"] > 1e-2 or lat_parity["rank1_mismatches"] > 0:
            raise GuardError(f"FaceStore parity failed at N={actual_n}: {lat_parity}")

        n_key = str(req_n)
        scaling_results[n_key] = {
            "requested_n": n_target,
            "actual_n": actual_n,
            "gallery_photos": gal_state["n_photos"],
            "utk_distractors_used": max(0, actual_n - min(actual_n, n_base) - topup_used),
            "topup_tinyface_distractors_used": topup_used,
            "tau_strong": round(float(tau_s), 4),
            "tau_possible": round(float(tau_p), 4),
            "n_eff": round(float(bundle.openset.n_eff(actual_n)), 2),
            "overall": _compute_retrieval_metrics(ranks, tscs, tau_s, tau_p),
            "long_child_to_adult": _compute_retrieval_metrics(
                ranks[buckets == "long_child_to_adult"], tscs[buckets == "long_child_to_adult"], tau_s, tau_p
            ),
            "long_adult_to_adult": _compute_retrieval_metrics(
                ranks[buckets == "long_adult_to_adult"], tscs[buckets == "long_adult_to_adult"], tau_s, tau_p
            ),
            "matched_1k_subset_overall": _compute_retrieval_metrics(
                ranks[in_1k_mask], tscs[in_1k_mask], tau_s, tau_p
            ),
            "matched_1k_subset_child": _compute_retrieval_metrics(
                ranks[in_1k_mask & (buckets == "long_child_to_adult")],
                tscs[in_1k_mask & (buckets == "long_child_to_adult")],
                tau_s, tau_p,
            ),
            "facestore_latency_and_parity": lat_parity,
            "elapsed_sec": round(time.perf_counter() - t_n0, 2),
        }

        # Requirement (3): Strangers at this gallery size N
        gal_face_raw = np.stack(
            [_norm_vec(ph["embedding"]) for rec in gal_list for ph in rec["photos"] if _is_valid_vec(ph.get("embedding"))]
        ).astype(np.float32)

        def _max_raw_cos(q_mat: np.ndarray) -> np.ndarray:
            if q_mat.shape[0] == 0:
                return np.empty((0,), dtype=np.float32)
            out_mc = np.empty(q_mat.shape[0], dtype=np.float32)
            for b_s in range(0, q_mat.shape[0], 256):
                b_e = min(b_s + 256, q_mat.shape[0])
                sims_b = q_mat[b_s:b_e] @ gal_face_raw.T
                out_mc[b_s:b_e] = np.max(sims_b, axis=1)
            return out_mc

        utk_str_out = score_v3_queries_batched(
            utk_all_embs, utk_all_quals, utk_all_ea, utk_all_peri, gal_state, bundle,
            batch_size=batch_size, collect_top_k=1, target_indices=None,
        )
        utk_max = utk_str_out["max_scores"]
        utk_max_rc = _max_raw_cos(utk_all_embs)
        utk_clean_mask = utk_max_rc < 0.55
        by_bin_res: Dict[str, Any] = {}
        nondup_by_bin_res: Dict[str, Any] = {}
        for bname, sl in bin_slices.items():
            by_bin_res[bname] = _compute_fpir_metrics(utk_max[sl], tau_s, tau_p)
            sl_clean = utk_clean_mask[sl]
            nondup_by_bin_res[bname] = _compute_fpir_metrics(utk_max[sl][sl_clean], tau_s, tau_p)

        calfw_res = None
        if calfw_embs.shape[0] > 0:
            calfw_out = score_v3_queries_batched(
                calfw_embs, calfw_quals, calfw_ea, calfw_peri, gal_state, bundle,
                batch_size=batch_size, collect_top_k=1, target_indices=None,
            )
            calfw_res = _compute_fpir_metrics(calfw_out["max_scores"], tau_s, tau_p)

        stranger_results[n_key] = {
            "requested_n": n_target,
            "actual_n": actual_n,
            "tau_strong": round(float(tau_s), 4),
            "tau_possible": round(float(tau_p), 4),
            "n_eff": round(float(bundle.openset.n_eff(actual_n)), 2),
            "utk_all_2000": _compute_fpir_metrics(utk_max, tau_s, tau_p),
            "utk_by_age_bin": by_bin_res,
            "utk_nondup_lt_055_all": _compute_fpir_metrics(utk_max[utk_clean_mask], tau_s, tau_p),
            "utk_nondup_lt_055_by_age_bin": nondup_by_bin_res,
            "utk_suspected_dup_ge_055_count": int(np.sum(~utk_clean_mask)),
            "calfw_adult_200": calfw_res,
        }

        ov = scaling_results[n_key]["overall"]
        lc = scaling_results[n_key]["long_child_to_adult"]
        la = scaling_results[n_key]["long_adult_to_adult"]
        st_all = stranger_results[n_key]["utk_all_2000"]
        print(
            f"   [N={actual_n:5d}] Overall R1={ov['r1']}% T10={ov['r10']}% | "
            f"Child->Adult R1={lc['r1']}% T10={lc['r10']}% T50={lc['r50']}% STR={lc['strong_recall']}% | "
            f"Adult->Adult R1={la['r1']}% | "
            f"UTK Stranger FPIR={st_all['strong_fpir_pct']}%/{st_all['possible_plus_fpir_pct']}% | "
            f"{lat_parity['cpu_ms_median']} ms/q",
            flush=True,
        )

        del gal_state
        gc.collect()

    return {
        "gallery_scaling": scaling_results,
        "age_stratified_stranger_fpir": stranger_results,
    }


# ---------------------------------------------------------------------------
# Requirement (4): genderage.onnx MAE & Gender Accuracy Audit by Age Decade
# ---------------------------------------------------------------------------


def audit_genderage_on_utkface(
    records: Sequence[Dict[str, Any]],
    est_ages: np.ndarray,
    gender_logits: np.ndarray,
    has_face: np.ndarray,
    embeddings: Optional[np.ndarray] = None,
    child_detector: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Audits `genderage.onnx` age MAE, signed bias, within-5y/10y accuracy, and gender
    classification accuracy overall and per UTKFace age decade.
    InsightFace `genderage.onnx` convention: argmax(logits[:2]) == 1 -> 'M', 0 -> 'F'.
    UTKFace filename convention: gender == 0 -> 'M', 1 -> 'F'.
    """
    n_total = len(records)
    hf = np.asarray(has_face, dtype=bool)
    ea = np.asarray(est_ages, dtype=np.float64)
    gl = np.asarray(gender_logits, dtype=np.float64)

    valid_idx = [
        i for i in range(n_total)
        if hf[i] and np.isfinite(ea[i]) and np.all(np.isfinite(gl[i]))
    ]
    if not valid_idx:
        raise GuardError("No valid genderage predictions found for UTKFace audit")

    idx_arr = np.array(valid_idx, dtype=np.int64)
    true_ages = np.array([float(records[i]["age"]) for i in valid_idx], dtype=np.float64)
    true_sex = np.array([str(records[i]["sex"]) for i in valid_idx])
    pred_ages = ea[idx_arr]
    pred_sex = np.where(np.argmax(gl[idx_arr], axis=1) == 1, "M", "F")

    p_child_probs = None
    if child_detector is not None and embeddings is not None:
        p_child_probs = child_detector.predict_prob(
            np.asarray(embeddings[idx_arr], dtype=np.float32),
            pred_ages,
        )

    def _summarize(mask: np.ndarray) -> Dict[str, Any]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"n": 0}
        err = pred_ages[mask] - true_ages[mask]
        abs_err = np.abs(err)
        sex_t = true_sex[mask]
        sex_p = pred_sex[mask]
        m_mask = sex_t == "M"
        f_mask = sex_t == "F"
        out = {
            "n": cnt,
            "age_mae": round(float(np.mean(abs_err)), 3),
            "age_rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "age_bias": round(float(np.mean(err)), 3),
            "within_5y_pct": round(float(np.mean(abs_err <= 5.0)) * 100.0, 2),
            "within_10y_pct": round(float(np.mean(abs_err <= 10.0)) * 100.0, 2),
            "gender_acc_pct": round(float(np.mean(sex_p == sex_t)) * 100.0, 2),
            "male_n": int(np.sum(m_mask)),
            "male_acc_pct": round(float(np.mean(sex_p[m_mask] == "M")) * 100.0, 2) if np.any(m_mask) else None,
            "female_n": int(np.sum(f_mask)),
            "female_acc_pct": round(float(np.mean(sex_p[f_mask] == "F")) * 100.0, 2) if np.any(f_mask) else None,
            "est_age_under15_pct": round(float(np.mean(pred_ages[mask] < 15.0)) * 100.0, 2),
        }
        if p_child_probs is not None:
            pc = p_child_probs[mask]
            out["child_detector_ge_0_5_pct"] = round(float(np.mean(pc >= 0.5)) * 100.0, 2)
            out["child_detector_mean_prob"] = round(float(np.mean(pc)), 4)
        return out

    all_mask = np.ones(len(valid_idx), dtype=bool)
    decades: Dict[str, Any] = {}
    for dname, lo, hi in AGE_DECADES:
        dmask = (true_ages >= lo) & (true_ages <= hi)
        decades[dname] = _summarize(dmask)

    child_bins: Dict[str, Any] = {}
    for bname, lo, hi in UTK_STRANGER_BINS:
        bmask = (true_ages >= lo) & (true_ages <= hi)
        child_bins[bname] = _summarize(bmask)

    return {
        "total_images": n_total,
        "detected_valid": len(valid_idx),
        "detection_rate_pct": round(100.0 * len(valid_idx) / max(1, n_total), 2),
        "overall": _summarize(all_mask),
        "by_decade": decades,
        "by_stranger_age_bin": child_bins,
    }


# ---------------------------------------------------------------------------
# Requirement (5): TinyFace 1:N Evaluation
# ---------------------------------------------------------------------------


def _score_raw_cosine_1n(
    q_embs: np.ndarray,
    gal_cents: np.ndarray,
    target_indices: np.ndarray,
    batch_size: int = 128,
    ks: Sequence[int] = (1, 5, 10, 20, 50),
) -> Dict[str, Any]:
    """Evaluates raw cosine 1:N retrieval against person centroids."""
    n_q = int(q_embs.shape[0])
    if n_q == 0 or gal_cents.shape[0] == 0:
        return {"n": 0, **{f"r{k}": 0.0 for k in ks}}
    qn = _norm_rows(q_embs)
    cn = _norm_rows(gal_cents)
    ranks = np.empty(n_q, dtype=np.int64)
    for s in range(0, n_q, batch_size):
        e = min(s + batch_size, n_q)
        sims = qn[s:e] @ cn.T
        for ri in range(e - s):
            tgt = int(target_indices[s + ri])
            row = sims[ri]
            ranks[s + ri] = int(np.sum(row > row[tgt])) + 1

    out: Dict[str, Any] = {"n": n_q}
    for k in ks:
        out[f"r{k}"] = round(float(np.mean(ranks <= k)) * 100.0, 2)
    return out


def evaluate_tinyface_1n(
    tiny_scans: Dict[str, List[Dict[str, Any]]],
    tiny_cache: Dict[str, Any],
    bundle: CalibrationBundle,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Evaluates TinyFace 1:N (Probe vs Gallery_Match + Gallery_Distractor).
    Reports BOTH:
      - `with_tiny_crop_fallback`: all Probe / Gallery_Match / Gallery_Distractor images
        with valid vectors (including bicubic direct-crop fallback for extreme <16px blurs)
      - `strict_scrfd_detected`: only SCRFD-detected gallery photos, with undetected probes
        counted in the full denominator as guaranteed misses!
    """
    path_to_idx = {_norm_key(p): i for i, p in enumerate(tiny_cache["paths"].tolist())}
    embs = tiny_cache["embeddings"]
    peris = tiny_cache["peri_vecs"]
    eas = tiny_cache["est_ages"]
    quals = tiny_cache["qualities"]
    has_face = tiny_cache["has_face"].astype(bool)
    det_mode = tiny_cache["det_mode"]

    def _run_mode(strict_scrfd: bool) -> Dict[str, Any]:
        allowed_modes = (DET_MODE_NATIVE, DET_MODE_PADDED, DET_MODE_UPSCALED) if strict_scrfd else (
            DET_MODE_NATIVE, DET_MODE_PADDED, DET_MODE_UPSCALED, DET_MODE_DIRECT_CROP
        )

        gm_by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in tiny_scans["Gallery_Match"]:
            idx = path_to_idx.get(_norm_key(rec["path"]))
            if idx is None or not has_face[idx] or int(det_mode[idx]) not in allowed_modes:
                continue
            gm_by_id[rec["subject_id"]].append({
                "path": rec["path"],
                "age": None,
                "embedding": embs[idx],
                "quality": float(quals[idx]),
                "est_age": float(eas[idx]) if np.isfinite(eas[idx]) else None,
                "peri_vec": peris[idx],
            })

        gallery_persons: List[Dict[str, Any]] = []
        gm_cent_list: List[np.ndarray] = []
        gm_sids_set: Set[str] = set()
        for sid in sorted(gm_by_id):
            photos = gm_by_id[sid]
            gallery_persons.append({"subject_id": sid, "photos": photos})
            gm_sids_set.add(sid)
            vecs_p = np.stack([_norm_vec(ph["embedding"]) for ph in photos]).astype(np.float32)
            quals_p = [float(ph["quality"]) for ph in photos]
            gm_cent_list.append(_compute_weighted_centroid(vecs_p, [None] * len(photos), quals_p))

        dist_added = 0
        for rec in tiny_scans["Gallery_Distractor"]:
            idx = path_to_idx.get(_norm_key(rec["path"]))
            if idx is None or not has_face[idx] or int(det_mode[idx]) not in allowed_modes:
                continue
            sid = rec["subject_id"]
            gallery_persons.append({
                "subject_id": sid,
                "photos": [{
                    "path": rec["path"],
                    "age": None,
                    "embedding": embs[idx],
                    "quality": float(quals[idx]),
                    "est_age": float(eas[idx]) if np.isfinite(eas[idx]) else None,
                    "peri_vec": peris[idx],
                }],
            })
            gm_cent_list.append(_norm_vec(embs[idx]))
            dist_added += 1

        gal_state = build_v3_gallery_state(gallery_persons, bundle)
        sid_to_idx = gal_state["sid_to_idx"]
        gal_cents_ca = np.stack(gm_cent_list).astype(np.float32)
        gal_cents_a = _norm_rows(gal_cents_ca[:, :512])
        gal_cents_b = _norm_rows(gal_cents_ca[:, 512:])

        # Keep full Probe denominator for strict mode (missing det or missing gallery mate = guaranteed miss!)
        all_probes = tiny_scans["Probe"]
        eval_q_embs, eval_q_quals, eval_q_eas, eval_q_peris, eval_tgt_idxs = [], [], [], [], []
        eval_to_probe_pos: List[int] = []
        missed_probes = 0
        for p_pos, rec in enumerate(all_probes):
            idx = path_to_idx.get(_norm_key(rec["path"]))
            sid = rec["subject_id"]
            ok_probe = (
                idx is not None
                and has_face[idx]
                and int(det_mode[idx]) in allowed_modes
                and sid in sid_to_idx
            )
            if not ok_probe:
                missed_probes += 1
                continue
            eval_q_embs.append(_norm_vec(embs[idx]))
            eval_q_quals.append(_clamp_q(quals[idx]))
            eval_q_eas.append(float(eas[idx]) if np.isfinite(eas[idx]) else np.nan)
            eval_q_peris.append(_norm_vec(peris[idx]))
            eval_tgt_idxs.append(sid_to_idx[sid])
            eval_to_probe_pos.append(p_pos)

        n_denom = len(all_probes)
        ranks_v3 = np.full(n_denom, gal_state["n_gal"] + 1, dtype=np.int64)
        tscs_v3 = np.full(n_denom, -1e9, dtype=np.float64)

        if eval_q_embs:
            qe = np.stack(eval_q_embs).astype(np.float32)
            qq = np.array(eval_q_quals, dtype=np.float32)
            qea = np.array(eval_q_eas, dtype=np.float32)
            qp = np.stack(eval_q_peris).astype(np.float32)
            tidx = np.array(eval_tgt_idxs, dtype=np.int64)

            v3_out = score_v3_queries_batched(
                qe, qq, qea, qp, gal_state, bundle,
                batch_size=batch_size, collect_top_k=50, target_indices=tidx,
            )
            for local_i, p_pos in enumerate(eval_to_probe_pos):
                ranks_v3[p_pos] = v3_out["target_ranks"][local_i]
                tscs_v3[p_pos] = v3_out["target_scores"][local_i]

            raw_ca = _score_raw_cosine_1n(qe, gal_cents_ca, tidx)
            raw_a = _score_raw_cosine_1n(_norm_rows(qe[:, :512]), gal_cents_a, tidx)
            raw_b = _score_raw_cosine_1n(_norm_rows(qe[:, 512:]), gal_cents_b, tidx)

            # Scale raw cosine recall to full probe denominator n_denom when missed_probes > 0
            scale_f = float(len(eval_q_embs)) / max(1.0, float(n_denom))
            for rd in (raw_ca, raw_a, raw_b):
                rd["evaluated_probes"] = len(eval_q_embs)
                rd["n_full_denominator"] = n_denom
                for k in (1, 5, 10, 20, 50):
                    rd[f"r{k}"] = round(rd[f"r{k}"] * scale_f, 2)
        else:
            raw_ca = raw_a = raw_b = {"n": 0, "r1": 0.0, "r5": 0.0, "r10": 0.0, "r20": 0.0, "r50": 0.0}

        tau_s, tau_p = bundle.openset.tier_thresholds(gal_state["n_gal"], alpha_strong=0.01, alpha_possible=0.08)
        v3_metrics = _compute_retrieval_metrics(ranks_v3, tscs_v3, tau_s, tau_p, ks=(1, 5, 10, 20, 50))
        v3_metrics["evaluated_probes"] = len(eval_q_embs)
        v3_metrics["missed_or_unmatched_probes"] = missed_probes

        del gal_state
        gc.collect()

        return {
            "gallery_match_ids": len(gm_sids_set),
            "gallery_distractor_ids": dist_added,
            "total_gallery_ids": len(gallery_persons),
            "total_probes": n_denom,
            "tau_strong": round(float(tau_s), 4),
            "tau_possible": round(float(tau_p), 4),
            "aimids_crossage_v3": v3_metrics,
            "raw_cosine_crossage": raw_ca,
            "raw_cosine_antelopev2": raw_a,
            "raw_cosine_child_ft": raw_b,
        }

    # Detection breakdown per split
    det_breakdown: Dict[str, Any] = {}
    for sp_name, recs in tiny_scans.items():
        idxs = [path_to_idx[_norm_key(r["path"])] for r in recs if _norm_key(r["path"]) in path_to_idx]
        modes = det_mode[np.array(idxs, dtype=np.int64)] if idxs else np.empty((0,), dtype=np.int8)
        det_breakdown[sp_name] = {
            "total": len(recs),
            "native": int(np.sum(modes == DET_MODE_NATIVE)),
            "padded": int(np.sum(modes == DET_MODE_PADDED)),
            "upscaled": int(np.sum(modes == DET_MODE_UPSCALED)),
            "direct_crop": int(np.sum(modes == DET_MODE_DIRECT_CROP)),
            "none": int(np.sum(modes == DET_MODE_NONE)),
        }

    return {
        "detection_breakdown": det_breakdown,
        "with_tiny_crop_fallback": _run_mode(strict_scrfd=False),
        "strict_scrfd_detected": _run_mode(strict_scrfd=True),
    }


# ---------------------------------------------------------------------------
# CSV / JSON Output Writers
# ---------------------------------------------------------------------------


def write_scale_outputs(results: Dict[str, Any], out_dir: str = DEFAULT_RESULTS_DIR) -> Dict[str, str]:
    """Writes structured JSON + CSV summary tables under `bench_results/scale/`."""
    os.makedirs(out_dir, exist_ok=True)
    summary_json = os.path.join(out_dir, "scale_eval_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(_round_dict_floats(results, ndigits=4), f, indent=2)

    paths_written = {"summary_json": summary_json}

    # 1. scaling_curve.csv
    gs = results.get("gallery_scaling", {})
    if gs:
        p_csv = os.path.join(out_dir, "scaling_curve.csv")
        with open(p_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "requested_n", "actual_n", "gallery_photos", "slice", "n_probes",
                "r1", "r5", "r10", "r20", "r50", "strong_recall", "possible_recall",
                "tau_strong", "tau_possible", "cpu_ms_median", "cpu_ms_p95",
            ])
            for nk in sorted(gs.keys(), key=lambda x: int(x)):
                row_g = gs[nk]
                lat = row_g["facestore_latency_and_parity"]
                for sl_name in ("overall", "long_child_to_adult", "long_adult_to_adult", "matched_1k_subset_child"):
                    m = row_g[sl_name]
                    w.writerow([
                        row_g["requested_n"], row_g["actual_n"], row_g["gallery_photos"], sl_name, m["n"],
                        m["r1"], m["r5"], m["r10"], m["r20"], m["r50"],
                        m["strong_recall"], m["possible_recall"],
                        row_g["tau_strong"], row_g["tau_possible"],
                        lat["cpu_ms_median"], lat["cpu_ms_p95"],
                    ])
        paths_written["scaling_curve_csv"] = p_csv

    # 2. stranger_fpir.csv
    sf = results.get("age_stratified_stranger_fpir", {})
    if sf:
        p_csv = os.path.join(out_dir, "stranger_fpir.csv")
        with open(p_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "requested_n", "actual_n", "stranger_bin", "n",
                "strong_fpir_pct", "possible_plus_fpir_pct", "tau_strong", "tau_possible", "n_eff",
            ])
            for nk in sorted(sf.keys(), key=lambda x: int(x)):
                row_s = sf[nk]
                for bname, bm in row_s["utk_by_age_bin"].items():
                    w.writerow([
                        row_s["requested_n"], row_s["actual_n"], bname, bm["n"],
                        bm["strong_fpir_pct"], bm["possible_plus_fpir_pct"],
                        row_s["tau_strong"], row_s["tau_possible"], row_s["n_eff"],
                    ])
                all_m = row_s["utk_all_2000"]
                w.writerow([
                    row_s["requested_n"], row_s["actual_n"], "utk_all_2000", all_m["n"],
                    all_m["strong_fpir_pct"], all_m["possible_plus_fpir_pct"],
                    row_s["tau_strong"], row_s["tau_possible"], row_s["n_eff"],
                ])
                nd_all = row_s.get("utk_nondup_lt_055_all")
                if nd_all:
                    w.writerow([
                        row_s["requested_n"], row_s["actual_n"], "utk_nondup_lt_055_all", nd_all["n"],
                        nd_all["strong_fpir_pct"], nd_all["possible_plus_fpir_pct"],
                        row_s["tau_strong"], row_s["tau_possible"], row_s["n_eff"],
                    ])
                for bname, bm in row_s.get("utk_nondup_lt_055_by_age_bin", {}).items():
                    w.writerow([
                        row_s["requested_n"], row_s["actual_n"], f"utk_nondup_lt_055_{bname}", bm["n"],
                        bm["strong_fpir_pct"], bm["possible_plus_fpir_pct"],
                        row_s["tau_strong"], row_s["tau_possible"], row_s["n_eff"],
                    ])
                cf_m = row_s.get("calfw_adult_200")
                if cf_m:
                    w.writerow([
                        row_s["requested_n"], row_s["actual_n"], "calfw_adult_200", cf_m["n"],
                        cf_m["strong_fpir_pct"], cf_m["possible_plus_fpir_pct"],
                        row_s["tau_strong"], row_s["tau_possible"], row_s["n_eff"],
                    ])
        paths_written["stranger_fpir_csv"] = p_csv

    # 3. genderage_decades.csv
    ga = results.get("genderage_audit", {})
    if ga:
        p_csv = os.path.join(out_dir, "genderage_decades.csv")
        with open(p_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "bucket", "n", "age_mae", "age_rmse", "age_bias",
                "within_5y_pct", "within_10y_pct", "gender_acc_pct", "male_acc_pct", "female_acc_pct",
            ])
            for bname, dm in list(ga.get("by_decade", {}).items()) + [("overall", ga.get("overall", {}))]:
                if dm.get("n", 0) == 0:
                    continue
                w.writerow([
                    bname, dm["n"], dm["age_mae"], dm["age_rmse"], dm["age_bias"],
                    dm["within_5y_pct"], dm["within_10y_pct"], dm["gender_acc_pct"],
                    dm.get("male_acc_pct"), dm.get("female_acc_pct"),
                ])
        paths_written["genderage_decades_csv"] = p_csv

    # 4. tinyface_1n.csv
    tf = results.get("tinyface_1n", {})
    if tf:
        p_csv = os.path.join(out_dir, "tinyface_1n.csv")
        with open(p_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["eval_mode", "method", "n_probes", "gallery_ids", "r1", "r5", "r10", "r20", "r50"])
            for mode_name in ("with_tiny_crop_fallback", "strict_scrfd_detected"):
                md = tf.get(mode_name)
                if not md:
                    continue
                for mname in ("aimids_crossage_v3", "raw_cosine_crossage", "raw_cosine_antelopev2", "raw_cosine_child_ft"):
                    mm = md.get(mname, {})
                    w.writerow([
                        mode_name, mname, md.get("total_probes"), md.get("total_gallery_ids"),
                        mm.get("r1"), mm.get("r5"), mm.get("r10"), mm.get("r20"), mm.get("r50"),
                    ])
        paths_written["tinyface_1n_csv"] = p_csv

    return paths_written


# ---------------------------------------------------------------------------
# End-to-End Pipeline Runner
# ---------------------------------------------------------------------------


def _build_person_dicts_from_cache(
    items_by_sid: Dict[str, List[Tuple[Optional[int], str]]],
    cache_data: Dict[str, Any],
) -> List[Dict[str, Any]]:
    path_to_idx = {_norm_key(p): i for i, p in enumerate(cache_data["paths"].tolist())}
    embs = cache_data["embeddings"]
    peris = cache_data["peri_vecs"]
    eas = cache_data["est_ages"]
    quals = cache_data["qualities"]
    has_face = cache_data["has_face"].astype(bool)

    persons: List[Dict[str, Any]] = []
    for sid in sorted(items_by_sid):
        photos: List[Dict[str, Any]] = []
        for age, path in items_by_sid[sid]:
            idx = path_to_idx.get(_norm_key(path))
            if idx is None or not has_face[idx]:
                continue
            photos.append({
                "path": path,
                "age": age,
                "embedding": embs[idx],
                "quality": float(quals[idx]),
                "est_age": float(eas[idx]) if np.isfinite(eas[idx]) else None,
                "peri_vec": peris[idx],
            })
        if photos:
            persons.append({"subject_id": sid, "photos": photos})
    return persons


def run_scale_eval(
    utk_root: str = DEFAULT_UTKFACE_ROOT,
    tiny_root: str = DEFAULT_TINYFACE_ROOT,
    cache_dir: str = DEFAULT_CACHE_DIR,
    results_dir: str = DEFAULT_RESULTS_DIR,
    use_gpu: bool = True,
    batch_size: int = 64,
    score_batch_size: int = 32,
    latency_n: int = 100,
    parity_n: int = 20,
    skip_tinyface: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 88, flush=True)
    print("  AI-MIDS Scale Evaluation: Gallery Scaling (1K..25K), Stranger FPIR, Gender/Age, TinyFace", flush=True)
    print("=" * 88, flush=True)

    onnx_path = resolve_onnx_path(None)
    onnx_sha = sha256_file_if_exists(onnx_path)
    bundle_path = resolve_bundle_path("aimids_crossage")
    bundle = CalibrationBundle.load(bundle_path)
    if bundle.crossage_v3 is None:
        raise GuardError(f"Expected v3 CalibrationBundle at {bundle_path}")

    # 1. Scan UTKFace, TinyFace, and 2,814-ID Two-Case spec
    utk_records, utk_skipped = scan_utkface(utk_root)
    print(f">> Scanned UTKFace: {len(utk_records)} valid images ({utk_skipped} skipped)", flush=True)

    tiny_scans = None
    tiny_all_paths: List[str] = []
    if not skip_tinyface:
        tiny_scans = scan_tinyface(tiny_root)
        tiny_all_paths = [
            rec["path"]
            for sp in ("Probe", "Gallery_Match", "Gallery_Distractor")
            for rec in tiny_scans[sp]
        ]
        print(
            f">> Scanned TinyFace: Probe={len(tiny_scans['Probe'])}, "
            f"Gallery_Match={len(tiny_scans['Gallery_Match'])}, "
            f"Gallery_Distractor={len(tiny_scans['Gallery_Distractor'])}",
            flush=True,
        )

    tc_spec = build_twocase_2814_spec()
    print(
        f">> Built Two-Case spec: {len(tc_spec['c2_gal'])} gallery IDs, "
        f"{len(tc_spec['c2_probes'])} Case-2 probes, {len(tc_spec['all_paths'])} unique paths",
        flush=True,
    )

    # 2. Lazy GPU Engine & Caches
    eng_holder: Dict[str, Any] = {"engine": None, "providers": {}}

    def _get_engine() -> Any:
        if eng_holder["engine"] is None:
            try:
                import onnxruntime as ort
                ort.set_default_logger_severity(3)
            except Exception:
                pass
            eng = load_engine_lazy("aimids_crossage", use_gpu=use_gpu, use_tta=True, onnx_path=onnx_path)
            eng_holder["engine"] = eng
            eng_holder["providers"] = get_engine_providers(eng)
            if use_gpu and not getattr(eng, "use_gpu", False):
                print("WARNING: CUDA requested but engine fell back to CPU.", flush=True)
        return eng_holder["engine"]

    extraction_summaries: Dict[str, Any] = {}
    try:
        tc_seed_map = load_strict_child_ft_seed_map(cache_dir=cache_dir, onnx_path=onnx_path)
        tc_cache_path = os.path.join(cache_dir, "scale_cache_twocase_aimids_crossage_child_ft_tta.npz")
        tc_cache, extraction_summaries["twocase"] = extract_dataset_crossage_cache(
            "TwoCase-2814", tc_spec["all_paths"], tc_cache_path,
            engine_factory=_get_engine, batch_size=batch_size, allow_tiny_crop_fallback=False,
            seed_map=tc_seed_map, checkpoint_every=10000, onnx_sha256=onnx_sha, verify_sample=8,
        )

        utk_cache_path = os.path.join(cache_dir, "scale_cache_utkface_aimids_crossage_child_ft_tta.npz")
        utk_extra = {
            "true_ages": np.array([r["age"] for r in utk_records], dtype=np.int32),
            "true_genders": np.array([r["gender"] for r in utk_records], dtype=np.int32),
        }
        utk_cache, extraction_summaries["utkface"] = extract_dataset_crossage_cache(
            "UTKFace", [r["path"] for r in utk_records], utk_cache_path,
            engine_factory=_get_engine, batch_size=batch_size, allow_tiny_crop_fallback=False,
            padded_first=True, checkpoint_every=10000, extra_arrays=utk_extra, onnx_sha256=onnx_sha, verify_sample=8,
        )

        tiny_cache = None
        if not skip_tinyface and tiny_scans is not None:
            tiny_cache_path = os.path.join(cache_dir, "scale_cache_tinyface_aimids_crossage_child_ft_tta.npz")
            tiny_extra = {
                "splits": np.array([
                    rec["split"] for sp in ("Probe", "Gallery_Match", "Gallery_Distractor") for rec in tiny_scans[sp]
                ]),
                "subject_ids": np.array([
                    rec["subject_id"] for sp in ("Probe", "Gallery_Match", "Gallery_Distractor") for rec in tiny_scans[sp]
                ]),
            }
            tiny_cache, extraction_summaries["tinyface"] = extract_dataset_crossage_cache(
                "TinyFace", tiny_all_paths, tiny_cache_path,
                engine_factory=_get_engine, batch_size=batch_size, allow_tiny_crop_fallback=True,
                padded_first=True, checkpoint_every=25000, extra_arrays=tiny_extra, onnx_sha256=onnx_sha, verify_sample=8,
            )
    finally:
        if eng_holder["engine"] is not None:
            del eng_holder["engine"]
            eng_holder["engine"] = None
            gc.collect()

    # 3. Assemble UTKFace splits & Two-Case persons/probes
    utk_splits = build_utkface_stranger_and_distractor_splits(
        utk_records, has_face_mask=utk_cache["has_face"], per_bin=UTK_STRANGERS_PER_BIN, seed=seed
    )
    print(f">> UTKFace splits: {utk_splits['counts']}", flush=True)

    def _utk_idx_to_dict(idx: int, sid_prefix: str) -> Dict[str, Any]:
        rec = utk_records[idx]
        ea_v = utk_cache["est_ages"][idx]
        return {
            "subject_id": f"{sid_prefix}_{idx}",
            "photos": [{
                "path": rec["path"],
                "age": int(rec["age"]),
                "embedding": utk_cache["embeddings"][idx],
                "quality": float(utk_cache["qualities"][idx]),
                "est_age": float(ea_v) if np.isfinite(ea_v) else None,
                "peri_vec": utk_cache["peri_vecs"][idx],
            }],
        }

    def _utk_idx_to_probe(idx: int) -> Dict[str, Any]:
        rec = utk_records[idx]
        ea_v = utk_cache["est_ages"][idx]
        return {
            "path": rec["path"],
            "age": int(rec["age"]),
            "embedding": utk_cache["embeddings"][idx],
            "quality": float(utk_cache["qualities"][idx]),
            "est_age": float(ea_v) if np.isfinite(ea_v) else None,
            "peri_vec": utk_cache["peri_vecs"][idx],
        }

    utk_distractor_persons = [_utk_idx_to_dict(i, "utk_dist") for i in utk_splits["distractors"]]
    utk_strangers_by_bin = {
        bname: [_utk_idx_to_probe(i) for i in idxs]
        for bname, idxs in utk_splits["strangers_by_bin"].items()
    }

    twocase_persons = _build_person_dicts_from_cache(tc_spec["c2_gal"], tc_cache)
    tc_path_to_idx = {_norm_key(p): i for i, p in enumerate(tc_cache["paths"].tolist())}
    tc_has = tc_cache["has_face"].astype(bool)
    tc_gal_sids = {p["subject_id"] for p in twocase_persons}

    twocase_probes: List[Dict[str, Any]] = []
    for pr in tc_spec["c2_probes"]:
        idx = tc_path_to_idx.get(_norm_key(pr["path"]))
        if idx is None or not tc_has[idx] or pr["subject_id"] not in tc_gal_sids:
            continue
        ea_v = tc_cache["est_ages"][idx]
        twocase_probes.append({
            **pr,
            "embedding": tc_cache["embeddings"][idx],
            "quality": float(tc_cache["qualities"][idx]),
            "est_age": float(ea_v) if np.isfinite(ea_v) else None,
            "peri_vec": tc_cache["peri_vecs"][idx],
        })

    calfw_strangers: List[Dict[str, Any]] = []
    for pr in tc_spec["calfw_stranger_probes"]:
        idx = tc_path_to_idx.get(_norm_key(pr["path"]))
        if idx is None or not tc_has[idx]:
            continue
        ea_v = tc_cache["est_ages"][idx]
        calfw_strangers.append({
            "path": pr["path"],
            "embedding": tc_cache["embeddings"][idx],
            "quality": float(tc_cache["qualities"][idx]),
            "est_age": float(ea_v) if np.isfinite(ea_v) else None,
            "peri_vec": tc_cache["peri_vecs"][idx],
        })

    # Optional tinyface distractor top-up ONLY if 2,814 + UTK distractors < 25,000
    topup_persons: List[Dict[str, Any]] = []
    max_req_n = max(int(x) for x in SCALING_NS)
    if len(twocase_persons) + len(utk_distractor_persons) < max_req_n and tiny_cache is not None and tiny_scans is not None:
        need_topup = max_req_n - (len(twocase_persons) + len(utk_distractor_persons))
        t_p2i = {_norm_key(p): i for i, p in enumerate(tiny_cache["paths"].tolist())}
        t_hf = tiny_cache["has_face"].astype(bool)
        for rec in tiny_scans["Gallery_Distractor"]:
            idx = t_p2i.get(_norm_key(rec["path"]))
            if idx is None or not t_hf[idx]:
                continue
            ea_v = tiny_cache["est_ages"][idx]
            topup_persons.append({
                "subject_id": f"topup_{rec['subject_id']}",
                "photos": [{
                    "path": rec["path"],
                    "age": None,
                    "embedding": tiny_cache["embeddings"][idx],
                    "quality": float(tiny_cache["qualities"][idx]),
                    "est_age": float(ea_v) if np.isfinite(ea_v) else None,
                    "peri_vec": tiny_cache["peri_vecs"][idx],
                }],
            })
            if len(topup_persons) >= need_topup:
                break

    # 4. Run Requirements (2) & (3)
    print("\n>> Running Gallery-Size Scaling Curve & Age-Stratified Stranger FPIR...", flush=True)
    scale_and_stranger = run_scaling_and_stranger_eval(
        twocase_persons=twocase_persons,
        twocase_probes=twocase_probes,
        c2_ds=tc_spec["c2_ds"],
        utk_distractor_persons=utk_distractor_persons,
        utk_strangers_by_bin=utk_strangers_by_bin,
        calfw_strangers=calfw_strangers,
        bundle=bundle,
        scaling_ns=SCALING_NS,
        topup_persons=topup_persons,
        latency_n=latency_n,
        parity_n=parity_n,
        batch_size=score_batch_size,
        seed=seed,
    )

    # 5. Run Requirement (4): genderage.onnx audit on UTKFace
    print("\n>> Running genderage.onnx MAE & Gender Accuracy Audit on UTKFace...", flush=True)
    ga_audit = audit_genderage_on_utkface(
        utk_records,
        est_ages=utk_cache["est_ages"],
        gender_logits=utk_cache["gender_logits"],
        has_face=utk_cache["has_face"],
        embeddings=utk_cache["embeddings"],
        child_detector=bundle.crossage_v3.child_detector,
    )
    print(
        f"   UTKFace Overall: MAE={ga_audit['overall']['age_mae']}y | "
        f"Bias={ga_audit['overall']['age_bias']:+.2f}y | "
        f"GenderAcc={ga_audit['overall']['gender_acc_pct']}% | "
        f"DetRate={ga_audit['detection_rate_pct']}%",
        flush=True,
    )

    # 6. Run Requirement (5): TinyFace 1:N
    tinyface_res = None
    if not skip_tinyface and tiny_cache is not None and tiny_scans is not None:
        print("\n>> Running TinyFace 1:N (Probe vs Gallery_Match + Gallery_Distractor)...", flush=True)
        tinyface_res = evaluate_tinyface_1n(tiny_scans, tiny_cache, bundle, batch_size=score_batch_size)
        for mname in ("with_tiny_crop_fallback", "strict_scrfd_detected"):
            md = tinyface_res[mname]
            v3m = md["aimids_crossage_v3"]
            rcm = md["raw_cosine_crossage"]
            print(
                f"   TinyFace [{mname:23s}] gal={md['total_gallery_ids']} | "
                f"v3 R1={v3m['r1']}% T5={v3m['r5']}% T10={v3m['r10']}% T20={v3m['r20']}% | "
                f"rawCos R1={rcm['r1']}% T10={rcm['r10']}%",
                flush=True,
            )

    git_head = "unknown"
    try:
        proc = subprocess.run(["git", "-C", MAIN_DIR, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        if proc.returncode == 0:
            git_head = proc.stdout.strip()
    except Exception:
        pass

    results = {
        "provenance": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "git_head": git_head,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "faiss": getattr(faiss, "__version__", "unknown"),
            "engine_name": "aimids_crossage",
            "onnx_path": onnx_path,
            "onnx_sha256": onnx_sha,
            "bundle_path": bundle_path,
            "bundle_sha256": sha256_file_if_exists(bundle_path),
            "engine_providers": eng_holder["providers"],
            "utk_root": utk_root,
            "tiny_root": None if skip_tinyface else tiny_root,
        },
        "extraction": extraction_summaries,
        "utkface_splits": utk_splits["counts"],
        "gallery_scaling": scale_and_stranger["gallery_scaling"],
        "age_stratified_stranger_fpir": scale_and_stranger["age_stratified_stranger_fpir"],
        "genderage_audit": ga_audit,
        "tinyface_1n": tinyface_res,
    }
    written = write_scale_outputs(results, out_dir=results_dir)
    print(f"\n>> Saved scale evaluation outputs to {results_dir}: {list(written.values())}", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="AI-MIDS Large-Scale Evaluation Suite")
    parser.add_argument("--utk-root", default=DEFAULT_UTKFACE_ROOT)
    parser.add_argument("--tiny-root", default=DEFAULT_TINYFACE_ROOT)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution instead of CUDA GPU")
    parser.add_argument("--batch-size", type=int, default=64, help="GPU recognition/genderage batch size")
    parser.add_argument("--score-batch-size", type=int, default=32, help="CPU scoring batch size")
    parser.add_argument("--latency-n", type=int, default=100, help="Single-query FaceStore latency sample count")
    parser.add_argument("--parity-n", type=int, default=20, help="Single-query FaceStore parity check count")
    parser.add_argument("--skip-tinyface", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_scale_eval(
        utk_root=args.utk_root,
        tiny_root=args.tiny_root,
        cache_dir=args.cache_dir,
        results_dir=args.results_dir,
        use_gpu=not args.cpu,
        batch_size=args.batch_size,
        score_batch_size=args.score_batch_size,
        latency_n=args.latency_n,
        parity_n=args.parity_n,
        skip_tinyface=args.skip_tinyface,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
