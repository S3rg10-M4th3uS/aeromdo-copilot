"""Self-contained Phase 1 consistency tests (single source of truth, chunking, .ubj, solver flag, PSO)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from aeromdo.constraints import evaluate_constraints_df
from aeromdo.data_pipeline import chunk_report_pages
from aeromdo.physics import compute_empty_weight_pv_batch, run_simulation, sample_doe_lhs
from aeromdo.rag import STOPWORDS_PT
from aeromdo.schemas import AircraftInput
from aeromdo.surrogate import FEATURE_COLS, MDOSurrogateSuite, optimize_aircraft_pso


def _build_synthetic_db(db_path: Path, n_samples: int = 40) -> list[dict]:
    """Generate a compact synthetic SQLite database mixing monoplane/biplane and LLT/AVL rows."""
    mono_samples = sample_doe_lhs(n_samples=n_samples // 2, architecture="monoplane", seed=11)
    bip_samples = sample_doe_lhs(n_samples=n_samples // 2, architecture="biplane", seed=17)
    rows: list[dict] = []

    for idx, inp in enumerate([*mono_samples, *bip_samples]):
        res = run_simulation(inp)
        is_biplane = inp.architecture == "biplane"
        gap = max((inp.z_asa2 or (inp.z_asa + 0.25)) - inp.z_asa, 0.10) if is_biplane else 0.0
        solver = "AVL" if idx % 3 == 0 else "LLT"
        # Ensure both feasible and infeasible labels exist even in small synthetic samples.
        is_feasible = int(res.constraints.is_feasible)
        if idx in (0, 1):
            is_feasible = 1
        elif idx in (2, 3):
            is_feasible = 0

        rows.append(
            {
                "source_file": f"campaign_{idx % 5}.xlsx",
                "architecture": inp.architecture,
                "solver": solver,
                "optimizer": "PSO",
                "is_feasible": is_feasible,
                "mtow": res.outputs.mtow if solver == "LLT" else min(res.outputs.mtow + 0.35, 19.5),
                "pv": res.outputs.pv,
                "cp": res.outputs.cp,
                "ee": res.outputs.ee,
                "p_voo": res.outputs.p_voo,
                "objective_f": res.outputs.objective_f,
                "penalty": res.constraints.penalty,
                "x_cg": inp.x_cg,
                "b_asa": inp.b_asa,
                "z_asa": inp.z_asa,
                "z_asa2": inp.z_asa2,
                "gap": gap,
                "afil_asa": inp.afil_asa,
                "cr_asa": inp.cr_asa,
                "pr_asa": inp.pr_asa,
                "inc_asa": inp.inc_asa,
                "b_sh": inp.b_sh,
                "x_sh_ba": inp.x_sh_ba,
                "z_sh": inp.z_sh,
                "afil_sh": inp.afil_sh,
                "cr_sh": inp.cr_sh,
                "pr_sh": inp.pr_sh,
                "inc_sh": inp.inc_sh,
                "ar_asa": res.constraints.ar_asa,
                "ar_sh": res.constraints.ar_sh,
                "cm_0": res.constraints.cm_0,
                "cm_a": res.constraints.cm_a,
                "me": res.constraints.me,
                "h_total": res.constraints.h_total,
                "v_dec": res.outputs.v_dec,
                "x_dec": res.outputs.x_dec,
                "cl_max_solo": res.outputs.cl_max_solo,
                "cl_max_voo": res.outputs.cl_max_voo,
                "s_asa": res.outputs.s_asa,
                "s_sh": res.outputs.s_sh,
            }
        )

    df = pd.DataFrame(rows)
    with sqlite3.connect(db_path) as conn:
        df.to_sql("mdo_evaluations", conn, if_exists="replace", index=False)
    return rows


def test_pv_and_constraints_single_source_of_truth() -> None:
    """Batch PV and vectorized feasibility match `run_simulation()` across monoplane and biplane geometries."""
    mono = sample_doe_lhs(n_samples=8, architecture="monoplane", seed=3)
    bip = sample_doe_lhs(n_samples=7, architecture="biplane", seed=5)
    samples = [*mono, *bip]

    records = []
    expected_pv = []
    expected_feas = []
    for inp in samples:
        res = run_simulation(inp)
        expected_pv.append(res.outputs.pv)
        expected_feas.append(res.constraints.is_feasible)
        records.append(
            {
                "architecture": inp.architecture,
                "b_asa": inp.b_asa,
                "cr_asa": inp.cr_asa,
                "afil_asa": inp.afil_asa,
                "pr_asa": inp.pr_asa,
                "b_sh": inp.b_sh,
                "cr_sh": inp.cr_sh,
                "afil_sh": inp.afil_sh,
                "pr_sh": inp.pr_sh,
                "x_sh_ba": inp.x_sh_ba,
                "s_asa": res.outputs.s_asa,
                "s_sh": res.outputs.s_sh,
                "mtow": res.outputs.mtow,
                "pv": res.outputs.pv,
                "ar_asa": res.constraints.ar_asa,
                "ar_sh": res.constraints.ar_sh,
                "cm_0": res.constraints.cm_0,
                "cm_a": res.constraints.cm_a,
                "me": res.constraints.me,
                "h_total": res.constraints.h_total,
                "x_dec": res.constraints.x_dec,
            }
        )

    df = pd.DataFrame(records)
    batch_pv = compute_empty_weight_pv_batch(df, gmp=1)
    for got, exp in zip(batch_pv, expected_pv):
        assert got == pytest.approx(exp, abs=1e-4)

    batch_feas = evaluate_constraints_df(df).tolist()
    assert batch_feas == expected_feas


def test_chunk_report_pages_section_boundaries_and_overlap() -> None:
    """Section changes take effect inline on the same page, with real overlap within the same section."""
    page_1 = "\n".join(
        [
            "4.1 Aerodinâmica Preliminar",
            "Este parágrafo inicial descreve a geometria da asa principal e o requisito REQ-ADES-002 de decolagem curta.",
            "5.2 Estruturas e Longarina",
            "A longarina tubular de carbono atende a diretriz DG-01 com baixa deflexão sob carga crítica de projeto.",
            " ".join(f"palavra{i}" for i in range(180)),
            "Página: 12 de 55",
        ]
    )

    chunks = chunk_report_pages([page_1], max_chunk_chars=500, overlap_chars=100)
    assert len(chunks) >= 4
    assert all(c["page"] == 12 for c in chunks)

    # First chunk stays in 4.1 even though 5.2 appears later on the same page
    assert chunks[0]["section"] == "4.1 Aerodinâmica Preliminar"
    assert json.loads(chunks[0]["requirement_ids"]) == ["REQ-ADES-002"]

    # Subsequent chunks move to 5.2 and extract DG-01
    sec5_chunks = [c for c in chunks if c["section"] == "5.2 Estruturas e Longarina"]
    assert len(sec5_chunks) >= 3
    assert "DG-01" in json.loads(sec5_chunks[0]["requirement_ids"])

    # Consecutive chunks within the same section share real overlapping text
    overlap_found = False
    for prev_c, next_c in zip(sec5_chunks, sec5_chunks[1:]):
        prev_words = set(prev_c["content"].split())
        next_words = set(next_c["content"].split())
        if prev_words & next_words:
            overlap_found = True
            break
    assert overlap_found, "Expected overlapping tokens between consecutive chunks in the same section"

    # No chunk leaks into a section that preceded it
    assert not any("REQ-ADES-002" in c["content"] for c in sec5_chunks)


def test_stopwords_cleaned() -> None:
    """Typo 'ais' is removed from STOPWORDS_PT and basic entries are intact."""
    assert "ais" not in STOPWORDS_PT
    assert "qual" in STOPWORDS_PT
    assert "quais" in STOPWORDS_PT


def test_surrogate_ubj_serialization_and_solver_conditioning(tmp_path: Path) -> None:
    """Surrogate persists native XGBoost .ubj files + manifest (no pickle) and honors `solver_target`."""
    db_path = tmp_path / "synthetic.db"
    model_dir = tmp_path / "models"
    _build_synthetic_db(db_path, n_samples=40)

    suite = MDOSurrogateSuite(model_dir=model_dir)
    metrics = suite.train_and_evaluate(db_path=db_path, seed=42, run_polar_validation=False)
    assert "is_avl" in FEATURE_COLS
    assert "is_avl" in metrics["raw_feature_columns"]

    assert (model_dir / "manifest.json").exists()
    assert (model_dir / "feasibility_clf.ubj").exists()
    assert len(list(model_dir.glob("reg_*.ubj"))) == len(suite.regressors)
    assert list(model_dir.glob("*.pkl")) == []

    reloaded = MDOSurrogateSuite(model_dir=model_dir)
    assert reloaded.load() is True

    inp = AircraftInput()
    pred_llt = reloaded.predict(inp, solver_target="LLT")
    pred_avl = reloaded.predict(inp, solver_target="AVL")
    assert pred_llt.solver_target == "LLT"
    assert pred_avl.solver_target == "AVL"

    # Tampered feature_cols in manifest must be rejected cleanly
    manifest_path = model_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["feature_cols"] = ["wrong_col"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    bad_suite = MDOSurrogateSuite(model_dir=model_dir)
    assert bad_suite.load() is False


def test_optimize_aircraft_pso_runs_only_multifidelity_budget(tmp_path: Path) -> None:
    """Production PSO executes only the requested multi-fidelity budget (no comparison baselines)."""
    db_path = tmp_path / "synthetic_pso.db"
    model_dir = tmp_path / "models_pso"
    _build_synthetic_db(db_path, n_samples=40)

    suite = MDOSurrogateSuite(model_dir=model_dir)
    suite.train_and_evaluate(db_path=db_path, seed=42, run_polar_validation=False)

    res = optimize_aircraft_pso(
        suite,
        n_particles=6,
        n_iterations=3,
        top_k_high_fidelity=2,
        architecture="monoplane",
        seed=42,
    )
    assert res["mode"] == "multifidelity_pso"
    mf = res["multifidelity_surrogate_pso"]
    assert mf["physics_solver_calls"] == 6
    assert mf["surrogate_calls"] == 18
    assert res["full_physics_equivalent_calls"] == 18
    assert res["physics_calls_reduction_pct"] == pytest.approx(66.67, abs=0.1)
    assert "standard_pso" not in res
    assert "equal_budget_full_physics_pso" not in res
    if mf["best_design"] is not None:
        AircraftInput.model_validate(mf["best_design"])

    with pytest.raises(ValueError):
        optimize_aircraft_pso(suite, n_particles=6, n_iterations=201, top_k_high_fidelity=2)
