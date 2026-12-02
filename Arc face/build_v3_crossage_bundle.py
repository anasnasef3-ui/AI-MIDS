"""
build_v3_crossage_bundle.py - Builds the production v3 `calib_aimids_crossage.npz` (+ .json)
using the Wave 3B Fast No-EMD dual-branch stack (`antelopev2` + `aimids_adaface_ir101_child_ft.onnx`).

Fits all components strictly on external/disjoint sets matching `eval_wave3b_two_case.py`:
  - LAG Cohort (1,200 faces / 600 adult enrollment cohort; 0 overlap with eval/CALFW/AgeDB/FG-NET/CAF/ECAF)
  - CALFW folds 0..1 for 2-branch BOSARIS+QMag and Close QMF
  - 350 disjoint CALFW non-mates against non-overlapping unified gallery for OpenSetCalibrator
  - COVE 1:1 conformal verifier on raw 1024-d LAG embeddings

Never modifies `calib_antelopev2.npz`, `calib_aimids_scratch_ir50_crossage.npz`, or `.db` files.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ARC_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_DIR = os.path.dirname(ARC_DIR)
for _p in (ARC_DIR, MAIN_DIR):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, MAIN_DIR)
sys.path.insert(0, ARC_DIR)

from bench_datasets import (
    load_cache,
    load_calfw_local,
    load_fgnet_gallery,
    load_lag_cohort_identities,
    load_quality_cache,
    normalize_identity,
    parse_agedb_images,
    parse_caf_images,
    parse_ecaf_images,
)
from calibration import (
    SCHEMA_VERSION_V3,
    CalibrationBundle,
    ChildDetector,
    CoveCalibrator,
    CrossAgeV3Stack,
    ExternalCohortASNorm,
    LeaceSubspaceTransform,
    MultiBranchBosarisQMag,
    OpenSetCalibrator,
    QMFCalibrator,
    WeightedASNormScorer,
    compute_age_subspace_basis,
    pool_mean_lse,
    project_subspace,
    resolve_bundle_path,
)
from full_pipeline_eval import (
    DEFAULT_AGEDB_IMAGES_DIR,
    DEFAULT_CAF_ROOT,
    DEFAULT_CALFW_ROOT,
    DEFAULT_ECAF_ROOT,
    DEFAULT_FGNET_ROOT,
    build_unified_5dataset_plan,
)
from strict_eval import (
    get_cache_path,
    load_cacd_finetune_identities,
    load_calfw_official,
)

DEFAULT_SCRATCH_BASE = (
    r"C:\Users\Administrator\.gemini\antigravity\brain\3eff92c0-4c07-4664-929f-0c6fa444a84d\scratch"
)
DEFAULT_LAG_CACHE = os.path.join(ARC_DIR, "pretrained", "lag_cohort_cache.npz")
DEFAULT_LAG_CHILD = os.path.join(DEFAULT_SCRATCH_BASE, "wave3b", "child_ft_embs_lag.npz")
DEFAULT_META_CHILD = os.path.join(DEFAULT_SCRATCH_BASE, "wave3b", "child_ft_embs_meta.npz")
DEFAULT_SIDECAR_DIR = os.path.join(DEFAULT_SCRATCH_BASE, "wave2_sidecars")
DEFAULT_EXTRA_CROSSAGE = os.path.join(DEFAULT_SCRATCH_BASE, "exp_u15_gpu_aimids_crossage.npz")


def _norm_key(p: str) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def _norm_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    return (arr / nrm).astype(np.float32) if nrm > 1e-12 else arr.astype(np.float32)


def _norm_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def _fuse_2(va: np.ndarray, vb: np.ndarray, wa: float = 0.55, wb: float = 0.45) -> np.ndarray:
    if va.ndim == 1:
        return _norm_vec(np.concatenate([np.sqrt(wa) * _norm_vec(va), np.sqrt(wb) * _norm_vec(vb)]))
    return _norm_rows(np.concatenate([np.sqrt(wa) * _norm_rows(va), np.sqrt(wb) * _norm_rows(vb)], axis=1))


def _clamp_q(q: Any) -> float:
    try:
        qf = float(q)
        if np.isfinite(qf):
            return float(min(max(qf, 0.25), 1.0))
    except (TypeError, ValueError):
        pass
    return 1.0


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


def _fit_qmf_standardized(
    asnorm_z: np.ndarray,
    raw_sim: np.ndarray,
    labels: np.ndarray,
    q_min: np.ndarray,
    l2_reg: float = 1e-2,
) -> QMFCalibrator:
    """Matches `fit_qmf_weighted(..., standardize_for_reg=True)` used in Wave 2/3 evaluation."""
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    z = np.asarray(asnorm_z, dtype=np.float64).reshape(-1)
    r = np.asarray(raw_sim, dtype=np.float64).reshape(-1)
    q = np.clip(np.asarray(q_min, dtype=np.float64).reshape(-1), 0.25, 1.0)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    sw = np.where(y == 1, 0.5 / max(1, n_pos), 0.5 / max(1, n_neg))

    mz, sz = float(np.mean(z)), max(float(np.std(z)), 1e-3)
    mr, sr = float(np.mean(r)), max(float(np.std(r)), 1e-3)
    mq, sq = float(np.mean(q)), max(float(np.std(q)), 1e-3)
    Xs = np.column_stack([(z - mz) / sz, (r - mr) / sr, (q - mq) / sq])
    reg = max(float(l2_reg), 0.0)

    def _obj(theta):
        w, b = theta[:3], theta[3]
        lg = Xs @ w + b
        loss = float(np.sum(sw * (np.logaddexp(0.0, lg) - y * lg))) + 0.5 * reg * float(np.sum(w * w))
        diff = sw * (expit(lg) - y)
        return loss, np.concatenate([(Xs.T @ diff) + reg * w, [float(np.sum(diff))]])

    x0 = np.array([1.0, 0.5, 0.0, -1.0], dtype=np.float64)
    bounds = [(1e-3, None), (0.0, None), (None, None), (None, None)]
    res = minimize(_obj, x0, jac=True, method="L-BFGS-B", bounds=bounds)
    ws, bs = res.x[:3], float(res.x[3])

    w0 = ws[0] / sz
    w1 = ws[1] / sr
    w2 = ws[2] / sq
    b_orig = bs - w0 * mz - w1 * mr - w2 * mq
    weights5 = np.array([w0, w1, w2, 0.0, 0.0], dtype=np.float64)

    llrs = z * w0 + r * w1 + q * w2 + b_orig
    imp_med = float(np.median(llrs[y == 0]))
    gen_med = float(np.median(llrs[y == 1]))
    span = max(gen_med - imp_med, 4.0)
    return QMFCalibrator(
        weights=weights5,
        bias=b_orig,
        cosine_shift=float(imp_med + 0.60 * span),
        cosine_scale=float(max(span / 4.2, 1.8)),
    )


def _load_dataset_caches(
    meta_child_path: str,
    sidecar_dir: str,
    extra_crossage_path: str,
) -> Dict[str, Any]:
    ca_emb: Dict[str, np.ndarray] = {}
    ca_qual: Dict[str, float] = {}
    for tag in ("fgnet", "ecaf", "caf", "agedb30", "calfw"):
        cp = get_cache_path(ARC_DIR, tag, "aimids_crossage", use_tta=True, onnx_path=None)
        if os.path.isfile(cp):
            with np.load(cp, allow_pickle=False) as d:
                qs = d["qualities"] if "qualities" in d else np.ones(len(d["paths"]), dtype=np.float32)
                for p, e, q in zip(d["paths"].tolist(), d["embeddings"], qs):
                    if np.isfinite(e).all() and np.linalg.norm(e) > 1e-6:
                        nk = _norm_key(p)
                        ca_emb[nk] = _norm_vec(e)
                        ca_qual[nk] = _clamp_q(q)
    if extra_crossage_path and os.path.isfile(extra_crossage_path):
        with np.load(extra_crossage_path, allow_pickle=False) as d:
            qs = d["qualities"] if "qualities" in d else np.ones(len(d["paths"]), dtype=np.float32)
            for p, e, q in zip(d["paths"].tolist(), d["embeddings"], qs):
                if np.isfinite(e).all() and np.linalg.norm(e) > 1e-6:
                    nk = _norm_key(p)
                    if nk not in ca_emb:
                        ca_emb[nk] = _norm_vec(e)
                        ca_qual[nk] = _clamp_q(q)

    with np.load(meta_child_path, allow_pickle=False) as cm:
        meta_paths = [_norm_key(p) for p in cm["paths"].tolist()]
        emb_child = _norm_rows(cm["emb_child_ft"])
        peri_child = _norm_rows(cm["peri_child_ft"].astype(np.float32))

    with np.load(os.path.join(sidecar_dir, "sidecars_meta.npz"), allow_pickle=False) as sm:
        sc_paths = [_norm_key(p) for p in sm["paths"].tolist()]
        assert sc_paths == meta_paths, "sidecars_meta paths do not match child_ft_embs_meta!"
        est_age = sm["est_age"].astype(np.float32)
        peri_ca_old = _norm_rows(sm["peri_vec"].astype(np.float32))

    peri_a = _norm_rows(peri_ca_old[:, :512])
    emb_a: Dict[str, np.ndarray] = {}
    emb_b: Dict[str, np.ndarray] = {}
    emb_ca: Dict[str, np.ndarray] = {}
    peri_ca: Dict[str, np.ndarray] = {}
    est_age_map: Dict[str, float] = {}
    qual_map: Dict[str, float] = {}

    for i, nk in enumerate(meta_paths):
        if nk not in ca_emb:
            continue
        va = _norm_vec(ca_emb[nk][:512])
        vb = emb_child[i]
        emb_a[nk] = va
        emb_b[nk] = vb
        emb_ca[nk] = _fuse_2(va, vb)
        peri_ca[nk] = _fuse_2(peri_a[i], peri_child[i])
        est_age_map[nk] = float(est_age[i])
        qual_map[nk] = ca_qual.get(nk, 1.0)

    return {
        "emb_a": emb_a,
        "emb_b": emb_b,
        "emb_ca": emb_ca,
        "peri_ca": peri_ca,
        "est_age": est_age_map,
        "qual": qual_map,
    }


def build_v3_bundle(
    out_path: Optional[str] = None,
    lag_cache_path: str = DEFAULT_LAG_CACHE,
    lag_child_path: str = DEFAULT_LAG_CHILD,
    meta_child_path: str = DEFAULT_META_CHILD,
    sidecar_dir: str = DEFAULT_SIDECAR_DIR,
    extra_crossage_path: str = DEFAULT_EXTRA_CROSSAGE,
) -> CalibrationBundle:
    t0 = time.perf_counter()
    print(">> Building Wave 3B v3 CalibrationBundle for aimids_crossage...", flush=True)

    with np.load(lag_cache_path, allow_pickle=False) as ld, \
         np.load(lag_child_path, allow_pickle=False) as lc, \
         np.load(os.path.join(sidecar_dir, "sidecars_lag.npz"), allow_pickle=False) as sl:
        lag_idents = [str(x) for x in ld["identities"].tolist()]
        lag_is_young = ld["is_young"].astype(bool)
        assert [str(x) for x in lc["identities"].tolist()] == lag_idents
        assert [str(x) for x in sl["identities"].tolist()] == lag_idents
        assert np.array_equal(lc["is_young"].astype(bool), lag_is_young)
        assert np.array_equal(sl["is_young"].astype(bool), lag_is_young)

        lag_ant = _norm_rows(ld["antelopev2"])
        lag_child = _norm_rows(lc["emb_child_ft"])
        lag_ca = _fuse_2(lag_ant, lag_child)
        lag_est_age = sl["est_age"].astype(np.float32)

        lag_peri_a = _norm_rows(sl["peri_vec"][:, :512].astype(np.float32))
        lag_peri_b = _norm_rows(lc["peri_child_ft"].astype(np.float32))
        lag_peri = _fuse_2(lag_peri_a, lag_peri_b)

    adm = ~lag_is_young
    print(f"   LAG external cohort: {len(lag_idents)} faces ({int(np.sum(lag_is_young))} young / {int(np.sum(adm))} adult)", flush=True)

    # 1. Fit ChildDetector, LEACE+rSVD5 transforms, unclamped WeightedASNorm, peri & close branches
    cdet = ChildDetector.fit(lag_ca, lag_est_age, lag_is_young, l2_reg=0.05)
    tf_a = LeaceSubspaceTransform.fit(lag_ant, lag_is_young, lag_idents, shrink=0.15, resid_svd_k=5)
    tf_b = LeaceSubspaceTransform.fit(lag_child, lag_is_young, lag_idents, shrink=0.15, resid_svd_k=5)
    asnorm_a = WeightedASNormScorer(tf_a.apply(lag_ant[adm]), top_k=40, std_floor=0.02, alpha_e=0.8)
    asnorm_b = WeightedASNormScorer(tf_b.apply(lag_child[adm]), top_k=40, std_floor=0.02, alpha_e=0.8)

    peri_proj_basis = compute_age_subspace_basis(lag_peri, lag_idents, lag_is_young, n_components=5)
    peri_asnorm = WeightedASNormScorer(
        project_subspace(lag_peri[adm], peri_proj_basis), top_k=40, std_floor=0.02, alpha_e=0.8
    )

    close_proj_basis = compute_age_subspace_basis(lag_ca, lag_idents, lag_is_young, n_components=5)
    asnorm_close = ExternalCohortASNorm(
        project_subspace(lag_ca[adm], close_proj_basis), top_k=200, std_floor=0.05
    )

    # 2. Load unified calibration plan (CALFW folds 0..1 QMF fit, 350 disjoint CALFW non-mates)
    cohort_ids = load_lag_cohort_identities()
    cacd_ids, _ = load_cacd_finetune_identities()
    calfw_pairs, _ = load_calfw_official(root=DEFAULT_CALFW_ROOT)
    fgnet_gal, fgnet_probes = load_fgnet_gallery(root=DEFAULT_FGNET_ROOT)
    ecaf_identities = parse_ecaf_images(root=DEFAULT_ECAF_ROOT)
    caf_identities = parse_caf_images(root=DEFAULT_CAF_ROOT)
    agedb_identities, _ = parse_agedb_images(DEFAULT_AGEDB_IMAGES_DIR)

    plan = build_unified_5dataset_plan(
        cohort_ids=cohort_ids,
        cacd_ids=cacd_ids,
        calfw_pairs=calfw_pairs,
        fgnet_gallery_by_id=fgnet_gal,
        fgnet_probes=fgnet_probes,
        ecaf_identities=ecaf_identities,
        caf_identities=caf_identities,
        agedb_identities=agedb_identities,
    )
    ds_cache = _load_dataset_caches(meta_child_path, sidecar_dir, extra_crossage_path)
    emb_a = ds_cache["emb_a"]
    emb_b = ds_cache["emb_b"]
    emb_ca = ds_cache["emb_ca"]
    peri_ca = ds_cache["peri_ca"]
    est_age_map = ds_cache["est_age"]
    qual_map = ds_cache["qual"]

    # 3. Fit MultiBranchBosarisQMag & Close QMF on CALFW folds 0..1
    fit_pairs = [
        (pa, pb, int(lbl))
        for pa, pb, lbl, _ in plan["fit_pairs"]
        if _norm_key(pa) in emb_ca and _norm_key(pb) in emb_ca
    ]
    nka_f = [_norm_key(pa) for pa, _, _ in fit_pairs]
    nkb_f = [_norm_key(pb) for _, pb, _ in fit_pairs]
    y_cf = np.array([lbl for _, _, lbl in fit_pairs], dtype=np.int32)
    qm_cf = np.array([min(qual_map.get(ka, 1.0), qual_map.get(kb, 1.0)) for ka, kb in zip(nka_f, nkb_f)], dtype=np.float64)

    pa_a = np.stack([emb_a[k] for k in nka_f]).astype(np.float32)
    pb_a = np.stack([emb_a[k] for k in nkb_f]).astype(np.float32)
    za_f, ra_f = asnorm_a.score_1to1(tf_a.apply(pa_a), tf_a.apply(pb_a))

    pa_b = np.stack([emb_b[k] for k in nka_f]).astype(np.float32)
    pb_b = np.stack([emb_b[k] for k in nkb_f]).astype(np.float32)
    zb_f, rb_f = asnorm_b.score_1to1(tf_b.apply(pa_b), tf_b.apply(pb_b))

    bosaris = MultiBranchBosarisQMag.fit([za_f, zb_f], [ra_f, rb_f], y_cf, qm_cf, l2_reg=1e-2)

    pa_cl = project_subspace(np.stack([emb_ca[k] for k in nka_f]).astype(np.float32), close_proj_basis)
    pb_cl = project_subspace(np.stack([emb_ca[k] for k in nkb_f]).astype(np.float32), close_proj_basis)
    rcl_f = np.clip(np.sum(pa_cl * pb_cl, axis=1), -1.0, 1.0).astype(np.float64)
    mu_a_cl, sig_a_cl = asnorm_close.enroll_stats(pa_cl)
    mu_b_cl, sig_b_cl = asnorm_close.enroll_stats(pb_cl)
    zcl_f = 0.5 * ((rcl_f - mu_a_cl) / sig_a_cl + (rcl_f - mu_b_cl) / sig_b_cl)
    qmf_cl = _fit_qmf_standardized(zcl_f, rcl_f, y_cf, qm_cf, l2_reg=1e-2)

    s0_nonmate = float(
        np.quantile(
            bosaris.predict_llr([za_f[y_cf == 0], zb_f[y_cf == 0]], [ra_f[y_cf == 0], rb_f[y_cf == 0]], qm_cf[y_cf == 0]),
            0.90,
        )
    )
    print(f"   Fit QMF & BOSARIS on {len(y_cf)} CALFW fold 0..1 pairs (s0_nonmate={s0_nonmate:.4f})", flush=True)

    v3_stack = CrossAgeV3Stack(
        tf_a=tf_a,
        tf_b=tf_b,
        asnorm_a=asnorm_a,
        asnorm_b=asnorm_b,
        bosaris=bosaris,
        child_detector=cdet,
        peri_proj_basis=peri_proj_basis,
        peri_asnorm=peri_asnorm,
        s0_nonmate=s0_nonmate,
        gap_gamma=0.50,
        w_peri=0.10,
        peri_top_k=50,
        lse_beta=1.0,
        lse_alpha=0.30,
        w_a=0.55,
        w_b=0.45,
    )

    # 4. Fit OpenSetCalibrator on 350 disjoint non-mate probes against unified non-overlapping gallery
    nm_probes = [(nk, p) for nk, p in plan["calib_nonmate_probes"] if _norm_key(p) in emb_ca]
    nm_set = {nk for nk, _ in nm_probes}
    nm_nks = [_norm_key(p) for _, p in nm_probes]

    gal_by_id = plan["gallery_by_id"]
    rng = np.random.default_rng(123)
    valid_sids = [sid for sid in sorted(gal_by_id.keys()) if normalize_identity(sid) not in nm_set]
    rng.shuffle(valid_sids)

    kept_sids = []
    cent_a_l, cent_b_l, cent_cl_l, cent_p_l = [], [], [], []
    fb_a_l, fb_b_l, f_cl_l, f_pid_idx_l = [], [], [], []
    c_quals_l, f_quals_l = [], []
    kn_age_min_l, raw_emb_l, est_age_l = [], [], []

    for sid in valid_sids:
        items = [(a, p, _norm_key(p)) for a, p in gal_by_id[sid] if _norm_key(p) in emb_ca]
        if not items:
            continue
        p_idx = len(kept_sids)
        kept_sids.append(sid)
        nks = [nk for _, _, nk in items]
        ages = [a for a, _, _ in items]
        quals = [qual_map.get(nk, 1.0) for nk in nks]

        va = tf_a.apply(np.stack([emb_a[nk] for nk in nks]).astype(np.float32))
        vb = tf_b.apply(np.stack([emb_b[nk] for nk in nks]).astype(np.float32))
        vc_raw = np.stack([emb_ca[nk] for nk in nks]).astype(np.float32)
        vcl = project_subspace(vc_raw, close_proj_basis)
        vp = project_subspace(np.stack([peri_ca[nk] for nk in nks]).astype(np.float32), peri_proj_basis)

        cent_a_l.append(_compute_weighted_centroid(va, ages, quals))
        cent_b_l.append(_compute_weighted_centroid(vb, ages, quals))
        cent_cl_l.append(_compute_weighted_centroid(vcl, ages, quals))
        cent_p_l.append(_compute_weighted_centroid(vp, ages, quals))
        fb_a_l.extend(va)
        fb_b_l.extend(vb)
        f_cl_l.extend(vcl)
        c_quals_l.append(max(quals))
        raw_emb_l.append(_norm_vec(np.mean(vc_raw, axis=0)))
        est_age_l.append(float(np.mean([est_age_map[nk] for nk in nks])))
        kna = [float(a) for a in ages if a is not None]
        kn_age_min_l.append(min(kna) if kna else np.nan)
        for qv in quals:
            f_pid_idx_l.append(p_idx)
            f_quals_l.append(qv)

    n_gal = len(kept_sids)
    cent_a = np.stack(cent_a_l).astype(np.float32)
    cent_b = np.stack(cent_b_l).astype(np.float32)
    cent_cl = np.stack(cent_cl_l).astype(np.float32)
    cent_p = np.stack(cent_p_l).astype(np.float32)
    fb_a = np.stack(fb_a_l).astype(np.float32)
    fb_b = np.stack(fb_b_l).astype(np.float32)
    f_cl = np.stack(f_cl_l).astype(np.float32)
    f_pid_idx = np.array(f_pid_idx_l, dtype=np.int64)
    c_quals = np.array(c_quals_l, dtype=np.float64)
    f_quals = np.array(f_quals_l, dtype=np.float64)

    kn_arr = np.array(kn_age_min_l, dtype=np.float64)
    p_vis = cdet.predict_prob(np.stack(raw_emb_l).astype(np.float32), np.array(est_age_l, dtype=np.float64))
    p_child_gal = np.where(np.isfinite(kn_arr), np.where(kn_arr < 15.0, 1.0, 0.0), p_vis)

    ca_mu, ca_sig = asnorm_a.enroll_stats(cent_a)
    fa_mu, fa_sig = asnorm_a.enroll_stats(fb_a)
    cb_mu, cb_sig = asnorm_b.enroll_stats(cent_b)
    fb_mu, fb_sig = asnorm_b.enroll_stats(fb_b)
    ccl_mu, ccl_sig = asnorm_close.enroll_stats(cent_cl)
    fcl_mu, fcl_sig = asnorm_close.enroll_stats(f_cl)
    peri_mu, peri_sig = peri_asnorm.enroll_stats(cent_p)

    S_nm = np.empty((len(nm_nks), n_gal), dtype=np.float64)
    for qi, nk in enumerate(nm_nks):
        qa_t = tf_a.apply(emb_a[nk])
        qb_t = tf_b.apply(emb_b[nk])
        qcl_t = project_subspace(emb_ca[nk], close_proj_basis)
        qp_t = project_subspace(peri_ca[nk], peri_proj_basis)
        q_p = qual_map.get(nk, 1.0)
        p_cq = float(cdet.predict_prob(emb_ca[nk], est_age_map[nk]))

        qmc = np.minimum(q_p, c_quals)
        qmf_v = np.minimum(q_p, f_quals)

        rca = (cent_a @ qa_t).astype(np.float64)
        rfa = (fb_a @ qa_t).astype(np.float64)
        psa = asnorm_a.probe_stats(qa_t)
        zca = asnorm_a.score_batch(qa_t, cand_mu=ca_mu, cand_sigma=ca_sig, raw_sims=rca, probe_stats=psa)
        zfa = asnorm_a.score_batch(qa_t, cand_mu=fa_mu, cand_sigma=fa_sig, raw_sims=rfa, probe_stats=psa)

        rcb = (cent_b @ qb_t).astype(np.float64)
        rfb = (fb_b @ qb_t).astype(np.float64)
        psb = asnorm_b.probe_stats(qb_t)
        zcb = asnorm_b.score_batch(qb_t, cand_mu=cb_mu, cand_sigma=cb_sig, raw_sims=rcb, probe_stats=psb)
        zfb = asnorm_b.score_batch(qb_t, cand_mu=fb_mu, cand_sigma=fb_sig, raw_sims=rfb, probe_stats=psb)

        llr_c_x = bosaris.predict_llr([zca, zcb], [rca, rcb], q_min=qmc)
        llr_f_x = bosaris.predict_llr([zfa, zfb], [rfa, rfb], q_min=qmf_v)
        sx = pool_mean_lse(llr_c_x, llr_f_x, f_pid_idx, n_gal, beta=1.0, alpha=0.30)

        rccl = (cent_cl @ qcl_t).astype(np.float64)
        rfcl = (f_cl @ qcl_t).astype(np.float64)
        pscl = asnorm_close.probe_stats(qcl_t)
        zccl = asnorm_close.score_batch(qcl_t, cand_mu=ccl_mu, cand_sigma=ccl_sig, raw_sims=rccl, probe_stats=pscl).astype(np.float64)
        zfcl = asnorm_close.score_batch(qcl_t, cand_mu=fcl_mu, cand_sigma=fcl_sig, raw_sims=rfcl, probe_stats=pscl).astype(np.float64)
        sc = pool_mean_lse(
            qmf_cl.predict_llr(zccl, rccl, q_min=qmc),
            qmf_cl.predict_llr(zfcl, rfcl, q_min=qmf_v),
            f_pid_idx, n_gal, beta=1.0, alpha=0.30,
        )

        px = (1.0 - p_cq) * p_child_gal
        row = (1.0 - px) * sc + px * sx
        row = row + 0.50 * np.maximum(0.0, row - s0_nonmate) * px

        kk = min(50, n_gal)
        cols = np.argpartition(row, -kk)[-kk:]
        psp = peri_asnorm.probe_stats(qp_t)
        raw_p = (cent_p[cols] @ qp_t).astype(np.float64)
        zp_sub = peri_asnorm.score_batch(qp_t, cand_mu=peri_mu[cols], cand_sigma=peri_sig[cols], raw_sims=raw_p, probe_stats=psp)
        delta = 0.10 * px[cols] * (zp_sub - float(np.median(zp_sub)))
        mask_out = np.ones(n_gal, dtype=bool)
        mask_out[cols] = False
        floor_top = float(np.max(row[mask_out])) + 1e-4 if np.any(mask_out) else -1e9
        row[cols] = np.maximum(row[cols] + delta, floor_top)
        S_nm[qi] = row

    cand_ns = sorted({n for n in [1, 50, 80, 150, 300, 600, 1000, 2000] if 1 <= n <= n_gal} | {n_gal})
    max_by_n = [np.max(S_nm[:, : min(n, n_gal)], axis=1).astype(np.float32) for n in cand_ns]
    base_samp = [
        S_nm[p_i, rng.choice(n_gal, size=min(300, n_gal), replace=False)].astype(np.float32)
        for p_i in range(min(200, len(nm_nks)))
    ]
    openset = OpenSetCalibrator.fit(cand_ns, max_by_n, np.concatenate(base_samp), tail_quantile=0.95)
    cove = CoveCalibrator.fit(lag_ca, lag_idents)

    bundle = CalibrationBundle(
        model_name="aimids_crossage",
        dim=1024,
        asnorm=asnorm_close,
        qmf=qmf_cl,
        openset=openset,
        cove=cove,
        proj_basis=close_proj_basis,
        photo_hybrid_weight=0.35,
        schema_version=SCHEMA_VERSION_V3,
        crossage_v3=v3_stack,
        metadata={
            "backbone_a": "antelopev2/glintr100",
            "backbone_b": "aimids_adaface_ir101_child_ft.onnx",
            "stack": "W3B_3_ant_plus_child_ft_W2_fast",
            "calib_nonmate_probes": len(nm_nks),
            "calib_gallery_size": n_gal,
        },
    )

    target_path = out_path or resolve_bundle_path("aimids_crossage")
    npz_out, json_out = bundle.save(target_path)
    ts, tp = bundle.openset.tier_thresholds(n_gal)
    print(
        f">> Saved v3 CalibrationBundle to {npz_out} (+ {os.path.basename(json_out)}) "
        f"in {time.perf_counter() - t0:.1f}s | tau_strong({n_gal})={ts:.4f}, tau_possible({n_gal})={tp:.4f}",
        flush=True,
    )
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Build production v3 CalibrationBundle for aimids_crossage.")
    parser.add_argument("--out", default=None, help="Output .npz path (defaults to Arc face/pretrained/calib_aimids_crossage.npz)")
    parser.add_argument("--lag-cache", default=DEFAULT_LAG_CACHE)
    parser.add_argument("--lag-child", default=DEFAULT_LAG_CHILD)
    parser.add_argument("--meta-child", default=DEFAULT_META_CHILD)
    parser.add_argument("--sidecar-dir", default=DEFAULT_SIDECAR_DIR)
    parser.add_argument("--extra-crossage", default=DEFAULT_EXTRA_CROSSAGE)
    args = parser.parse_args()

    build_v3_bundle(
        out_path=args.out,
        lag_cache_path=args.lag_cache,
        lag_child_path=args.lag_child,
        meta_child_path=args.meta_child,
        sidecar_dir=args.sidecar_dir,
        extra_crossage_path=args.extra_crossage,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
