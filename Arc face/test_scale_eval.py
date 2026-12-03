"""
test_scale_eval.py - Offline unit and integration tests for `scale_eval.py`.

Runs completely offline using synthetic embeddings, synthetic v3 CalibrationBundle,
synthetic temporary images, and mock engine callbacks (zero GPU or external asset
dependencies).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import json
import sys
import tempfile
import unittest

import cv2
import numpy as np

ARC_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_DIR = os.path.dirname(ARC_DIR)
for _p in (MAIN_DIR, ARC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
    WeightedASNormScorer,
    compute_age_subspace_basis,
    fit_qmf,
    project_subspace,
)
from scale_eval import (
    DET_MODE_DIRECT_CROP,
    DET_MODE_NATIVE,
    DET_MODE_NONE,
    DET_MODE_UPSCALED,
    audit_genderage_on_utkface,
    benchmark_facestore_latency_and_parity,
    build_utkface_stranger_and_distractor_splits,
    build_v3_gallery_state,
    evaluate_tinyface_1n,
    extract_dataset_crossage_cache,
    parse_tinyface_subject_id,
    parse_utkface_filename,
    run_scaling_and_stranger_eval,
    scan_tinyface,
    scan_utkface,
    score_v3_queries_batched,
    verify_cache_engine_parity,
    write_scale_outputs,
)
from strict_eval import GuardError


def _unit_rows(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    x = rng.normal(size=(n, d)).astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x


def _make_synthetic_v3_bundle(seed: int = 17) -> CalibrationBundle:
    rng = np.random.default_rng(seed)
    n_lag = 60
    lag_idents = [f"lag_{i // 2}" for i in range(n_lag)]
    lag_young = [bool(i % 2 == 0) for i in range(n_lag)]

    lag_a = _unit_rows(rng, n_lag, 512)
    lag_b = _unit_rows(rng, n_lag, 512)
    lag_ca = _unit_rows(rng, n_lag, 1024)
    lag_peri = _unit_rows(rng, n_lag, 1024)
    lag_ea = np.where(lag_young, rng.uniform(5, 13, n_lag), rng.uniform(22, 55, n_lag)).astype(np.float32)

    tf_a = LeaceSubspaceTransform.fit(lag_a, lag_young, lag_idents, shrink=0.15, resid_svd_k=3)
    tf_b = LeaceSubspaceTransform.fit(lag_b, lag_young, lag_idents, shrink=0.15, resid_svd_k=3)
    adm = ~np.array(lag_young, dtype=bool)
    asnorm_a = WeightedASNormScorer(tf_a.apply(lag_a[adm]), top_k=15, std_floor=0.02, alpha_e=0.8)
    asnorm_b = WeightedASNormScorer(tf_b.apply(lag_b[adm]), top_k=15, std_floor=0.02, alpha_e=0.8)

    peri_pb = compute_age_subspace_basis(lag_peri, lag_idents, lag_young, n_components=3)
    peri_asnorm = WeightedASNormScorer(project_subspace(lag_peri[adm], peri_pb), top_k=15, std_floor=0.02, alpha_e=0.8)
    close_pb = compute_age_subspace_basis(lag_ca, lag_idents, lag_young, n_components=3)
    asnorm_close = ExternalCohortASNorm(project_subspace(lag_ca[adm], close_pb), top_k=20, std_floor=0.05)

    za = np.concatenate([rng.normal(4.5, 1.0, 120), rng.normal(0.0, 1.0, 120)])
    zb = np.concatenate([rng.normal(4.2, 1.0, 120), rng.normal(0.0, 1.0, 120)])
    ra = np.clip(0.35 + 0.05 * za, -1.0, 1.0)
    rb = np.clip(0.32 + 0.05 * zb, -1.0, 1.0)
    y = np.array([1] * 120 + [0] * 120, dtype=np.int32)
    qm = rng.uniform(0.6, 1.0, 240)
    bosaris = MultiBranchBosarisQMag.fit([za, zb], [ra, rb], y, q_min=qm)
    qmf_cl = fit_qmf(0.5 * (za + zb), 0.5 * (ra + rb), y, q_min=qm)
    cdet = ChildDetector.fit(lag_ca, lag_ea, lag_young, l2_reg=0.05)

    v3_stack = CrossAgeV3Stack(
        tf_a=tf_a,
        tf_b=tf_b,
        asnorm_a=asnorm_a,
        asnorm_b=asnorm_b,
        bosaris=bosaris,
        child_detector=cdet,
        peri_proj_basis=peri_pb,
        peri_asnorm=peri_asnorm,
        s0_nonmate=-1.0,
        gap_gamma=0.5,
        w_peri=0.1,
        peri_top_k=10,
        lse_beta=1.0,
        lse_alpha=0.3,
    )

    base = rng.normal(-2.5, 1.2, 1000).astype(np.float32)
    n_grid = [1, 10, 30]
    max_rows = [np.max(rng.choice(base, size=(200, n), replace=True), axis=1) for n in n_grid]
    openset = OpenSetCalibrator.fit(n_grid, max_rows, base, tail_quantile=0.90)
    cove = CoveCalibrator.fit(_unit_rows(rng, 15, 1024), [f"c_{i}" for i in range(15)])

    return CalibrationBundle(
        model_name="aimids_crossage",
        dim=1024,
        asnorm=asnorm_close,
        qmf=qmf_cl,
        openset=openset,
        cove=cove,
        proj_basis=close_pb,
        photo_hybrid_weight=0.35,
        schema_version=SCHEMA_VERSION_V3,
        crossage_v3=v3_stack,
    )


def _write_dummy_jpg(path: str, size: Tuple[int, int] = (64, 64)) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = np.full((size[0], size[1], 3), 127, dtype=np.uint8)
    cv2.imwrite(path, img)


class TestScaleEval(unittest.TestCase):
    def test_utkface_scanner_and_stratified_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 6 per bin across 4 bins = 24 valid images + 2 invalid names
            bins_ages = {"0-12y": [3, 6, 8, 10, 11, 12], "13-17y": [13, 14, 15, 16, 17, 17],
                         "18-59y": [20, 25, 33, 41, 50, 58], "60+y": [60, 65, 72, 78, 85, 92]}
            for bname, ages in bins_ages.items():
                for idx, age in enumerate(ages):
                    g = idx % 2
                    _write_dummy_jpg(os.path.join(tmp, "sub", f"{age}_{g}_0_20170101_{bname}_{idx}.jpg"))
            _write_dummy_jpg(os.path.join(tmp, "bad_filename.jpg"))
            _write_dummy_jpg(os.path.join(tmp, "999_0_0_bad_age.jpg"))

            recs, skipped = scan_utkface(tmp)
            self.assertEqual(len(recs), 24)
            self.assertEqual(skipped, 2)
            p0 = parse_utkface_filename("25_0_1_20170116.jpg.chip.jpg")
            self.assertEqual((p0["age"], p0["gender"], p0["sex"], p0["race"]), (25, 0, "M", 1))
            p1 = parse_utkface_filename("8_1_2_20170116.jpg")
            self.assertEqual((p1["age"], p1["gender"], p1["sex"], p1["race"]), (8, 1, "F", 2))
            p2 = parse_utkface_filename("39_1_20170116174525125.jpg.chip.jpg")
            self.assertEqual((p2["age"], p2["gender"], p2["sex"], p2["race"]), (39, 1, "F", None))

            # Mark 1 image in 0-12y as undetected -> 5 remaining in 0-12y
            has_face = [True] * len(recs)
            for i, r in enumerate(recs):
                if r["age"] == 3:
                    has_face[i] = False
                    break

            splits = build_utkface_stranger_and_distractor_splits(recs, has_face_mask=has_face, per_bin=3, seed=7)
            self.assertEqual(len(splits["all_strangers"]), 12)
            self.assertEqual(len(splits["distractors"]), 11)
            self.assertTrue(set(splits["all_strangers"]).isdisjoint(set(splits["distractors"])))

            with self.assertRaises(GuardError):
                build_utkface_stranger_and_distractor_splits(recs, has_face_mask=has_face, per_bin=6, seed=7)

    def test_tinyface_scanner_nested_and_flat_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tset = os.path.join(tmp, "Testing_Set")
            _write_dummy_jpg(os.path.join(tset, "Probe", "101", "101_1.jpg"))
            _write_dummy_jpg(os.path.join(tset, "Probe", "102_2.jpg"))
            _write_dummy_jpg(os.path.join(tset, "Gallery_Match", "101", "101_0.jpg"))
            _write_dummy_jpg(os.path.join(tset, "Gallery_Match", "102_0.jpg"))
            _write_dummy_jpg(os.path.join(tset, "Gallery_Distractor", "101.jpg"))

            scans = scan_tinyface(tmp)
            self.assertEqual(len(scans["Probe"]), 2)
            self.assertEqual({r["subject_id"] for r in scans["Probe"]}, {"101", "102"})
            self.assertEqual({r["subject_id"] for r in scans["Gallery_Match"]}, {"101", "102"})
            # Distractor ID must never collide with Probe/Gallery_Match ID "101"
            dist_id = scans["Gallery_Distractor"][0]["subject_id"]
            self.assertEqual(dist_id, "dist_101")
            self.assertEqual(parse_tinyface_subject_id("55/img.jpg", "Probe"), "55")
            self.assertEqual(parse_tinyface_subject_id("55_3.jpg", "Gallery_Match"), "55")

    def test_extraction_cache_checkpoint_resume_and_parity(self):
        rng = np.random.default_rng(101)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in range(6):
                p = os.path.join(tmp, "imgs", f"img_{i}.jpg")
                _write_dummy_jpg(p, size=(32, 32))
                paths.append(p)
            cache_path = os.path.join(tmp, "cache.npz")

            fixed_embs = _unit_rows(rng, 6, 1024)
            fixed_peris = _unit_rows(rng, 6, 1024)
            path_idx = {os.path.normcase(os.path.abspath(p)): i for i, p in enumerate(paths)}

            class _FakeEngine:
                def embed(self, src):
                    idx = path_idx[os.path.normcase(os.path.abspath(src))]
                    if idx == 5:
                        return None
                    return {
                        "embedding": fixed_embs[idx],
                        "peri_vec": fixed_peris[idx],
                        "est_age": 20.0 + idx,
                        "quality": 0.8,
                    }

            call_counter = {"det": 0, "batch": 0}

            def _fake_detector(eng, img, allow_fb):
                call_counter["det"] += 1
                # Tag crop with deterministic pixel value so batch runner knows which image it came from
                # Check first call order via counter modulo or image content
                return img, np.array([4.0, 4.0, 28.0, 28.0], dtype=np.float32), np.array(
                    [[10.0, 12.0], [22.0, 12.0], [16.0, 16.0], [12.0, 22.0], [20.0, 22.0]], dtype=np.float32
                ), DET_MODE_NATIVE, 1.0

            def _fake_runner(eng, aimgs, maskeds, crops96):
                # Use call index tracked in fake runner
                start = call_counter["batch"]
                n = len(aimgs)
                call_counter["batch"] += n
                idxs = list(range(start, start + n))
                em = fixed_embs[idxs]
                pr = fixed_peris[idxs]
                ea = np.array([20.0 + i for i in idxs], dtype=np.float32)
                gl = np.array([[0.1, 0.9] for _ in idxs], dtype=np.float32)
                return em, pr, ea, gl

            # Make image 5 fail detection by returning None when det counter == 6
            def _det_skip_last(eng, img, allow_fb):
                idx_guess = call_counter["det"]
                call_counter["det"] += 1
                if idx_guess == 5:
                    return None, None, None, DET_MODE_NONE, 1.0
                return img, np.array([4.0, 4.0, 28.0, 28.0], dtype=np.float32), np.array(
                    [[10.0, 12.0], [22.0, 12.0], [16.0, 16.0], [12.0, 22.0], [20.0, 22.0]], dtype=np.float32
                ), DET_MODE_NATIVE, 1.0

            data1, sum1 = extract_dataset_crossage_cache(
                "unit", paths, cache_path,
                engine_factory=_FakeEngine, batch_size=2, checkpoint_every=3,
                onnx_sha256="sha_v1", verify_sample=4,
                batch_runner=_fake_runner, face_detector=_det_skip_last,
            )
            self.assertFalse(sum1["reused_cache"])
            self.assertEqual(sum1["has_face"], 5)
            self.assertEqual(sum1["det_none"], 1)
            self.assertEqual(sum1["parity"]["checked"], 4)
            self.assertGreaterEqual(sum1["parity"]["min_emb_cos"], 0.9999)

            # Second call with matching sha256 reuses cache without calling engine_factory
            data2, sum2 = extract_dataset_crossage_cache(
                "unit", paths, cache_path, engine_factory=None, onnx_sha256="sha_v1", verify_sample=0
            )
            self.assertTrue(sum2["reused_cache"])
            np.testing.assert_allclose(data2["embeddings"], data1["embeddings"])

            # Parity failure raises GuardError
            bad_data = dict(data1)
            bad_data["embeddings"] = data1["embeddings"].copy()
            bad_data["embeddings"][0] = -bad_data["embeddings"][0]
            with self.assertRaises(GuardError):
                verify_cache_engine_parity(bad_data, _FakeEngine(), sample_n=5, seed=0)

            # Seed map skips already-seeded paths without calling detector/runner
            seed_map = {
                os.path.normcase(os.path.abspath(paths[0])): {
                    "embedding": fixed_embs[0],
                    "peri_vec": fixed_peris[0],
                    "est_age": 20.0,
                    "quality": 0.8,
                }
            }
            seed_cache_path = os.path.join(tmp, "seeded.npz")
            det_calls = {"n": 0}

            def _det_count(eng, img, allow_fb):
                det_calls["n"] += 1
                return img, np.array([4.0, 4.0, 28.0, 28.0], dtype=np.float32), np.array(
                    [[10.0, 12.0], [22.0, 12.0], [16.0, 16.0], [12.0, 22.0], [20.0, 22.0]], dtype=np.float32
                ), DET_MODE_NATIVE, 1.0

            def _run_const(eng, aimgs, maskeds, crops96):
                m = len(aimgs)
                return fixed_embs[:m], fixed_peris[:m], np.full(m, 25.0, dtype=np.float32), np.zeros((m, 2), dtype=np.float32)

            d_seed, _ = extract_dataset_crossage_cache(
                "seed_unit", paths[:3], seed_cache_path,
                engine_factory=_FakeEngine, batch_size=2, seed_map=seed_map,
                onnx_sha256="sha_v1", verify_sample=0,
                batch_runner=_run_const, face_detector=_det_count,
            )
            self.assertEqual(det_calls["n"], 2)
            np.testing.assert_allclose(d_seed["embeddings"][0], fixed_embs[0])

    def test_v3_gallery_scoring_parity_with_facestore(self):
        rng = np.random.default_rng(202)
        bundle = _make_synthetic_v3_bundle(seed=17)

        persons = []
        for i in range(12):
            n_ph = 2 if i % 3 == 0 else 1
            base_v = _unit_rows(rng, 1, 1024)[0]
            base_p = _unit_rows(rng, 1, 1024)[0]
            photos = []
            for j in range(n_ph):
                noise = _unit_rows(rng, 1, 1024)[0] * 0.1
                v = base_v + noise
                v /= np.linalg.norm(v)
                photos.append({
                    "path": f"gal_{i}_{j}.jpg",
                    "age": 8 if i < 4 else (None if i < 8 else 32),
                    "embedding": v.astype(np.float32),
                    "quality": float(0.6 + 0.3 * (j % 2)),
                    "est_age": float(9.0 if i < 4 else 30.0),
                    "peri_vec": base_p.astype(np.float32),
                })
            persons.append({"subject_id": f"id_{i}", "photos": photos})

        probes = []
        for i in range(6):
            q_v = persons[i]["photos"][0]["embedding"] + _unit_rows(rng, 1, 1024)[0] * 0.15
            q_v /= np.linalg.norm(q_v)
            probes.append({
                "subject_id": f"id_{i}",
                "embedding": q_v.astype(np.float32),
                "quality": 0.85,
                "est_age": 28.0,
                "peri_vec": persons[i]["photos"][0]["peri_vec"],
            })

        gal_state = build_v3_gallery_state(persons, bundle)
        q_embs = np.stack([p["embedding"] for p in probes])
        q_quals = np.array([p["quality"] for p in probes], dtype=np.float32)
        q_eas = np.array([p["est_age"] for p in probes], dtype=np.float32)
        q_peris = np.stack([p["peri_vec"] for p in probes])
        tgt_idxs = np.array([gal_state["sid_to_idx"][p["subject_id"]] for p in probes], dtype=np.int64)

        vec_out = score_v3_queries_batched(
            q_embs, q_quals, q_eas, q_peris, gal_state, bundle,
            batch_size=3, collect_top_k=10, target_indices=tgt_idxs,
        )
        lat = benchmark_facestore_latency_and_parity(
            persons, probes, bundle, vec_out, gal_state["sids"], latency_n=6, parity_n=6
        )
        self.assertEqual(lat["rank1_mismatches"], 0)
        self.assertEqual(lat["tier_mismatches"], 0)
        self.assertLess(lat["max_llr_diff"], 2e-4)

    def test_scaling_curve_and_stranger_fpir_pipeline(self):
        rng = np.random.default_rng(303)
        bundle = _make_synthetic_v3_bundle(seed=19)

        twocase_persons = []
        c2_ds = {}
        twocase_probes = []
        for i in range(16):
            sid = f"tc_{i}"
            c2_ds[sid] = "fgnet" if i < 4 else ("caf" if i < 10 else "agedb")
            v = _unit_rows(rng, 1, 1024)[0]
            pv = _unit_rows(rng, 1, 1024)[0]
            twocase_persons.append({
                "subject_id": sid,
                "photos": [{"path": f"{sid}_g.jpg", "age": 8 if i < 10 else 25, "embedding": v, "quality": 0.9, "est_age": 9.0, "peri_vec": pv}],
            })
            qv = v + _unit_rows(rng, 1, 1024)[0] * 0.2
            qv /= np.linalg.norm(qv)
            twocase_probes.append({
                "subject_id": sid,
                "bucket": "long_child_to_adult" if i < 10 else "long_adult_to_adult",
                "embedding": qv.astype(np.float32),
                "quality": 0.85,
                "est_age": 30.0,
                "peri_vec": pv,
            })

        utk_dist = [
            {
                "subject_id": f"utk_{i}",
                "photos": [{"path": f"u_{i}.jpg", "age": 30, "embedding": _unit_rows(rng, 1, 1024)[0], "quality": 0.9, "est_age": 30.0, "peri_vec": _unit_rows(rng, 1, 1024)[0]}],
            }
            for i in range(24)
        ]
        utk_str_bins = {
            bname: [
                {"path": f"str_{bname}_{j}.jpg", "age": 10, "embedding": _unit_rows(rng, 1, 1024)[0], "quality": 0.9, "est_age": 12.0, "peri_vec": _unit_rows(rng, 1, 1024)[0]}
                for j in range(4)
            ]
            for bname in ("0-12y", "13-17y", "18-59y", "60+y")
        }

        res = run_scaling_and_stranger_eval(
            twocase_persons, twocase_probes, c2_ds, utk_dist, utk_str_bins, [],
            bundle, scaling_ns=(8, 16, 32), latency_n=5, parity_n=5, batch_size=4, seed=42,
        )
        gs = res["gallery_scaling"]
        sf = res["age_stratified_stranger_fpir"]
        self.assertEqual(gs["8"]["actual_n"], 8)
        self.assertEqual(gs["16"]["actual_n"], 16)
        self.assertEqual(gs["32"]["actual_n"], 32)
        self.assertLessEqual(gs["8"]["tau_strong"], gs["32"]["tau_strong"])
        self.assertEqual(sf["32"]["utk_all_2000"]["n"], 16)

    def test_genderage_audit_by_decade_and_convention(self):
        records = [
            {"path": "a.jpg", "age": 5, "gender": 0, "sex": "M"},   # 0-9y
            {"path": "b.jpg", "age": 25, "gender": 1, "sex": "F"},  # 20-29y
            {"path": "c.jpg", "age": 65, "gender": 0, "sex": "M"},  # 60-69y
            {"path": "d.jpg", "age": 82, "gender": 1, "sex": "F"},  # 80+y
        ]
        est_ages = np.array([7.0, 22.0, 60.0, 72.0], dtype=np.float32)  # errors: +2, -3, -5, -10 -> abs: 2,3,5,10 -> MAE=5.0
        # InsightFace gender logits: argmax==1 -> M, argmax==0 -> F
        gender_logits = np.array([
            [0.1, 2.0],   # M (correct)
            [2.0, 0.1],   # F (correct)
            [0.2, 1.5],   # M (correct)
            [0.1, 1.2],   # M (wrong, true F)
        ], dtype=np.float32)
        has_face = np.array([True, True, True, True], dtype=bool)
        audit = audit_genderage_on_utkface(records, est_ages, gender_logits, has_face)
        self.assertEqual(audit["overall"]["n"], 4)
        self.assertAlmostEqual(audit["overall"]["age_mae"], 5.0, places=3)
        self.assertAlmostEqual(audit["overall"]["age_bias"], -4.0, places=3)
        self.assertAlmostEqual(audit["overall"]["gender_acc_pct"], 75.0, places=2)
        self.assertAlmostEqual(audit["overall"]["male_acc_pct"], 100.0, places=2)
        self.assertAlmostEqual(audit["overall"]["female_acc_pct"], 50.0, places=2)
        self.assertAlmostEqual(audit["by_decade"]["0-9y"]["age_mae"], 2.0, places=3)
        self.assertAlmostEqual(audit["by_decade"]["80+y"]["age_mae"], 10.0, places=3)

    def test_tinyface_1n_strict_vs_fallback_and_outputs(self):
        rng = np.random.default_rng(404)
        bundle = _make_synthetic_v3_bundle(seed=23)

        v0 = _unit_rows(rng, 1, 1024)[0]
        v1 = _unit_rows(rng, 1, 1024)[0]
        v2 = _unit_rows(rng, 1, 1024)[0]
        pv = _unit_rows(rng, 1, 1024)[0]

        scans = {
            "Probe": [
                {"path": "p0.jpg", "split": "Probe", "subject_id": "id0"},
                {"path": "p1.jpg", "split": "Probe", "subject_id": "id1"},
                {"path": "p2.jpg", "split": "Probe", "subject_id": "id0"},
            ],
            "Gallery_Match": [
                {"path": "g0.jpg", "split": "Gallery_Match", "subject_id": "id0"},
                {"path": "g1.jpg", "split": "Gallery_Match", "subject_id": "id1"},
            ],
            "Gallery_Distractor": [
                {"path": "d0.jpg", "split": "Gallery_Distractor", "subject_id": "dist_d0"},
            ],
        }
        cache = {
            "paths": np.array(["p0.jpg", "p1.jpg", "p2.jpg", "g0.jpg", "g1.jpg", "d0.jpg"]),
            "embeddings": np.stack([v0, v1, np.zeros(1024, dtype=np.float32), v0, v1, v2]).astype(np.float32),
            "peri_vecs": np.stack([pv] * 6).astype(np.float32),
            "est_ages": np.array([25.0, 26.0, np.nan, 25.0, 26.0, 30.0], dtype=np.float32),
            "qualities": np.ones(6, dtype=np.float32),
            "has_face": np.array([True, True, False, True, True, True], dtype=bool),
            "det_mode": np.array(
                [DET_MODE_NATIVE, DET_MODE_DIRECT_CROP, DET_MODE_NONE, DET_MODE_NATIVE, DET_MODE_UPSCALED, DET_MODE_NATIVE],
                dtype=np.int8,
            ),
        }

        res = evaluate_tinyface_1n(scans, cache, bundle, batch_size=2)
        fb = res["with_tiny_crop_fallback"]
        st = res["strict_scrfd_detected"]
        # With fallback: 2 of 3 probes detected (p0, p1) and match exact gallery -> 66.67% R1
        self.assertEqual(fb["aimids_crossage_v3"]["evaluated_probes"], 2)
        self.assertAlmostEqual(fb["aimids_crossage_v3"]["r1"], 66.67, places=2)
        # Strict SCRFD: p1 is DIRECT_CROP so excluded -> only 1 of 3 probes evaluated -> 33.33% R1
        self.assertEqual(st["aimids_crossage_v3"]["evaluated_probes"], 1)
        self.assertAlmostEqual(st["aimids_crossage_v3"]["r1"], 33.33, places=2)

        with tempfile.TemporaryDirectory() as tmp:
            fake_results = {
                "gallery_scaling": {
                    "1000": {
                        "requested_n": 1000, "actual_n": 1000, "gallery_photos": 1200,
                        "tau_strong": 2.5, "tau_possible": 1.9,
                        "overall": {"n": 10, "r1": 80.0, "r5": 90.0, "r10": 90.0, "r20": 100.0, "r50": 100.0, "strong_recall": 60.0, "possible_recall": 70.0},
                        "long_child_to_adult": {"n": 6, "r1": 75.0, "r5": 83.3, "r10": 83.3, "r20": 100.0, "r50": 100.0, "strong_recall": 50.0, "possible_recall": 66.7},
                        "long_adult_to_adult": {"n": 4, "r1": 87.5, "r5": 100.0, "r10": 100.0, "r20": 100.0, "r50": 100.0, "strong_recall": 75.0, "possible_recall": 75.0},
                        "matched_1k_subset_child": {"n": 6, "r1": 75.0, "r5": 83.3, "r10": 83.3, "r20": 100.0, "r50": 100.0, "strong_recall": 50.0, "possible_recall": 66.7},
                        "facestore_latency_and_parity": {"cpu_ms_median": 5.2, "cpu_ms_p95": 6.1},
                    }
                },
                "age_stratified_stranger_fpir": {
                    "1000": {
                        "requested_n": 1000, "actual_n": 1000, "tau_strong": 2.5, "tau_possible": 1.9, "n_eff": 1000.0,
                        "utk_all_2000": {"n": 16, "strong_fpir_pct": 0.0, "possible_plus_fpir_pct": 6.25},
                        "utk_by_age_bin": {"0-12y": {"n": 4, "strong_fpir_pct": 0.0, "possible_plus_fpir_pct": 0.0}},
                    }
                },
                "genderage_audit": {
                    "overall": {"n": 4, "age_mae": 5.0, "age_rmse": 6.0, "age_bias": -4.0, "within_5y_pct": 75.0, "within_10y_pct": 100.0, "gender_acc_pct": 75.0, "male_acc_pct": 100.0, "female_acc_pct": 50.0},
                    "by_decade": {"0-9y": {"n": 1, "age_mae": 2.0, "age_rmse": 2.0, "age_bias": 2.0, "within_5y_pct": 100.0, "within_10y_pct": 100.0, "gender_acc_pct": 100.0, "male_acc_pct": 100.0, "female_acc_pct": None}},
                },
                "tinyface_1n": res,
            }
            written = write_scale_outputs(fake_results, out_dir=tmp)
            for p in written.values():
                self.assertTrue(os.path.isfile(p))
            with open(written["summary_json"], "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertIn("tinyface_1n", loaded)
            with open(written["scaling_curve_csv"], "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 5)

    def test_facestore_coarse_to_fine_parity_and_metadata_filters(self):
        from calibration import QMFCalibrator
        from store import FaceStore

        rng = np.random.default_rng(515)
        bundle = _make_synthetic_v3_bundle(seed=515)
        n_gal = 3200  # > 3000 triggers two-stage coarse-to-fine FAISS shortlisting

        persons = []
        raw_embs = _unit_rows(rng, n_gal, 1024)
        peris = _unit_rows(rng, n_gal, 1024)
        for i in range(n_gal):
            # Half male (est_gender=0.9), half female (est_gender=0.1);
            # first 100 have NaN est_gender/age to verify exclusion when filters are active
            if i < 100:
                age_v, ea_v, eg_v = None, None, None
            else:
                age_v = 10 if i % 4 == 0 else (35 if i % 4 != 3 else 70)
                ea_v = float(age_v)
                eg_v = 0.9 if (i % 2 == 0) else 0.1
            persons.append({
                "subject_id": f"p_{i}",
                "photos": [{
                    "path": f"p_{i}.jpg",
                    "age": age_v,
                    "embedding": raw_embs[i],
                    "quality": 0.9,
                    "est_age": ea_v,
                    "peri_vec": peris[i],
                    "est_gender": eg_v,
                }],
            })

        probes = []
        for idx in (120, 121, 504, 1503, 2999):
            qv = raw_embs[idx] + 0.08 * _unit_rows(rng, 1, 1024)[0]
            qv /= np.linalg.norm(qv)
            probes.append({
                "subject_id": f"p_{idx}",
                "embedding": qv.astype(np.float32),
                "quality": 0.9,
                "est_age": 35.0,
                "peri_vec": peris[idx],
                "est_gender": 0.9,
            })

        gal_state = build_v3_gallery_state(persons, bundle)
        vec_out = score_v3_queries_batched(
            np.stack([p["embedding"] for p in probes]),
            np.array([p["quality"] for p in probes], dtype=np.float32),
            np.array([p["est_age"] for p in probes], dtype=np.float32),
            np.stack([p["peri_vec"] for p in probes]),
            gal_state,
            bundle,
            batch_size=5,
            collect_top_k=10,
        )
        lat = benchmark_facestore_latency_and_parity(
            persons, probes, bundle, vec_out, gal_state["sids"], latency_n=5, parity_n=5
        )
        self.assertEqual(lat["rank1_mismatches"], 0)
        self.assertEqual(lat["tier_mismatches"], 0)
        self.assertLessEqual(lat["max_llr_diff"], 1e-3)

        # Metadata filters + n_eff_gal open-set scaling verification on FaceStore
        store = FaceStore(":memory:")
        try:
            store.set_calibration_bundle("aimids_crossage", bundle)
            sid_to_pid = {}
            for rec in persons[:3500]:  # 3,200 persons
                pid = store.add_person(rec["subject_id"])
                sid_to_pid[rec["subject_id"]] = pid
                ph = rec["photos"][0]
                store.add_photo(
                    pid, ph["embedding"], photo_path=ph["path"], age=ph["age"],
                    model="aimids_crossage", quality=ph["quality"],
                    est_age=ph["est_age"], peri_vec=ph["peri_vec"], est_gender=ph["est_gender"],
                )

            # Query matching p_120 (age=10, est_gender=0.9 male)
            q_m = probes[0]["embedding"]
            hits_any = store.search(q_m, k=10, model="aimids_crossage", gender="any", probe_est_age=35.0)
            self.assertEqual(hits_any[0]["person_id"], sid_to_pid["p_120"])

            hits_male_child = store.search(
                q_m, k=10, model="aimids_crossage", gender="male", min_age=5, max_age=15, probe_est_age=35.0
            )
            self.assertGreater(len(hits_male_child), 0)
            self.assertEqual(hits_male_child[0]["person_id"], sid_to_pid["p_120"])
            # n_eff_gal = count of i in [100..3199] with i%4==0 (always even -> male, age=10 in [5,15]) = 775
            expected_n_eff = sum(1 for i in range(100, n_gal) if (i % 2 == 0) and (i % 4 == 0))
            self.assertAlmostEqual(
                hits_male_child[0]["p_nonmate"],
                round(bundle.openset.p_nonmate(hits_male_child[0]["calibrated_llr"], expected_n_eff), 6),
                places=6,
            )

            # Female filter excludes p_120 (male) and NaN entries (0..99)
            hits_fem = store.search(q_m, k=10, model="aimids_crossage", gender="female", probe_est_age=35.0)
            self.assertFalse(any(h["person_id"] == sid_to_pid["p_120"] for h in hits_fem))
            nan_pids = {sid_to_pid[f"p_{i}"] for i in range(100)}
            self.assertFalse(any(h["person_id"] in nan_pids for h in hits_fem))

            # Impossible age range -> []
            self.assertEqual(
                store.search(q_m, k=10, model="aimids_crossage", min_age=95, max_age=105), []
            )
            with self.assertRaises(ValueError):
                store.search(q_m, k=10, model="aimids_crossage", gender="invalid_val")

            # Also verify cosine fallback filter & v2 calibrated filter
            store_fb = FaceStore(":memory:")
            try:
                p_m = store_fb.add_person("Male30")
                store_fb.add_photo(p_m, raw_embs[120][:512], age=30, model="uncal", est_gender=0.9)
                p_f = store_fb.add_person("Female65")
                store_fb.add_photo(p_f, raw_embs[120][:512], age=65, model="uncal", est_gender=0.1)
                self.assertEqual([h["person_id"] for h in store_fb.search(raw_embs[120][:512], model="uncal", gender="female")], [p_f])
                self.assertEqual([h["person_id"] for h in store_fb.search(raw_embs[120][:512], model="uncal", min_age=60)], [p_f])

                b_v2 = CalibrationBundle(
                    model_name="v2_m", dim=512,
                    asnorm=ExternalCohortASNorm(_unit_rows(rng, 25, 512), top_k=10, std_floor=0.05),
                    qmf=QMFCalibrator([1.0, 0.2, 0.0, 0.0, 0.0], -1.0),
                    openset=bundle.openset,
                )
                store_fb.set_calibration_bundle("v2_m", b_v2)
                pm2 = store_fb.add_person("V2M")
                store_fb.add_photo(pm2, raw_embs[120][:512], age=20, model="v2_m", est_gender=0.8)
                pf2 = store_fb.add_person("V2F")
                store_fb.add_photo(pf2, raw_embs[120][:512], age=55, model="v2_m", est_gender=0.2)
                res_v2_f = store_fb.search(raw_embs[120][:512], model="v2_m", gender="female", min_age=50)
                self.assertEqual([h["person_id"] for h in res_v2_f], [pf2])
                self.assertAlmostEqual(
                    res_v2_f[0]["p_nonmate"],
                    round(b_v2.openset.p_nonmate(res_v2_f[0]["calibrated_llr"], 1), 6),
                    places=6,
                )
            finally:
                store_fb.db.close()
        finally:
            store.db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
