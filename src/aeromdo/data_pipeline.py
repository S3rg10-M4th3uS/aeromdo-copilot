"""Data ingestion and normalization pipeline for MDO spreadsheets (~51k evaluations) and 2026 PDF Report."""

from __future__ import annotations

import glob
import json
import os
import re
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aeromdo.constraints import evaluate_constraints_df
from aeromdo.physics import compute_empty_weight_pv_batch


DEFAULT_RAW_DIR = Path(os.environ.get("AEROMDO_RAW_DIR", str(Path(__file__).resolve().parents[2] / "data" / "raw")))
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "aeromdo.db"


COLUMN_ALIASES: dict[str, str] = {
    "MTOW": "mtow",
    "F": "objective_f",
    "P": "penalty",
    "ATTE": "penalty",
    "INPUT.POTELE": "pot_ele",
    " INPUT.POTELE": "pot_ele",
    "INPUT.b_ASA": "b_asa",
    "INPUT.Z_ASA": "z_asa",
    "INPUT.Z_ASA2": "z_asa2",
    "INPUT.AFIL_ASA": "afil_asa",
    "INPUT.CR_ASA": "cr_asa",
    "INPUT.PR_ASA": "pr_asa",
    "INPUT.INC_ASA": "inc_asa",
    "INPUT.b_SH": "b_sh",
    "INPUT.X_SH_BA": "x_sh_ba",
    "INPUT.Z_SH": "z_sh",
    "INPUT.AFIL_SH": "afil_sh",
    "INPUT.CR_SH": "cr_sh",
    "INPUT.PR_SH": "pr_sh",
    "INPUT.INC_SH": "inc_sh",
    "CONSTRANTS.AR_ASA": "ar_asa",
    "CONSTRANTS.AR_SH": "ar_sh",
    "CONSTRANTS.CM_0": "cm_0",
    "CONSTRANTS.CM_A": "cm_a",
    "CONSTRANTS.ME": "me",
    "CONSTRANTS.GEOMETRIA.H": "h_total",
    "CONSTRANTS.GEOMETRIA.SOMA": "geom_soma",
    "CONSTRANTS.GEOMETRIA.ResFis": "geom_res_fis",
    "OUTPUT.V_DEC": "v_dec",
    "OUTPUT.X_DEC": "x_dec",
    "OUTPUT.CL_MAX_SOLO": "cl_max_solo",
    "OUTPUT.CL_MAX_VOO": "cl_max_voo",
    "OUTPUT.ESTOL_AV_SOLO": "estol_av_solo",
    "OUTPUT.ESTOL_AV_VOO": "estol_av_voo",
    "OUTPUT.ESTOL_ASA_SOLO": "estol_asa_solo",
    "OUTPUT.ESTOL_ASA_VOO": "estol_asa_voo",
    "OUTPUT.ESTOL_SH_SOLO": "estol_sh_solo",
    "OUTPUT.ESTOL_SH_VOO": "estol_sh_voo",
    "OUTPUT.X_CG": "x_cg_m",
    "OUTPUT.Z_CG": "z_cg_m",
    "OUTPUT.S_ASA": "s_asa",
    "OUTPUT.S_SH": "s_sh",
    "OUTPUT.AR_ASA": "out_ar_asa",
    "OUTPUT.AR_SH": "out_ar_sh",
    "OUTPUT.N_BEQ_COR": "n_beq_cor",
    "OUTPUT.LHT": "lht",
    "OUTPUT.GAP": "gap",
}


def parse_file_metadata(filepath: str) -> dict[str, str]:
    """Infer architecture (monoplane/biplane), aero solver (AVL/LLT), and optimizer (PSO/patternsearch) from filename."""
    fname = os.path.basename(filepath)
    upper = fname.upper()

    if "MONO" in upper or fname == "individuos.xlsx":
        architecture = "monoplane"
    else:
        architecture = "biplane"

    if "AVL" in upper:
        solver = "AVL"
    else:
        solver = "LLT"

    if "PARTICLE" in upper:
        optimizer = "PSO"
    elif "PATTERN" in upper:
        optimizer = "PatternSearch"
    else:
        optimizer = "PSO"

    return {
        "source_file": fname,
        "architecture": architecture,
        "solver": solver,
        "optimizer": optimizer,
    }


def _vectorized_pv_and_pvoo(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact Empty Weight (PV), Payload (CP), Efficiency (EE), PVOO (Eq. 1.1), and feasibility."""
    b_asa = df["b_asa"].to_numpy(dtype=float)
    cr_asa = df["cr_asa"].to_numpy(dtype=float)
    afil_asa = df["afil_asa"].to_numpy(dtype=float)
    pr_asa = df["pr_asa"].to_numpy(dtype=float)
    is_biplane = (df["architecture"] == "biplane").to_numpy()
    cp_asa = cr_asa * afil_asa

    pv = compute_empty_weight_pv_batch(df, gmp=1)
    mtow = df["mtow"].to_numpy(dtype=float)
    cp = np.maximum(mtow - pv, 0.0)
    ee = cp / np.maximum(pv, 1e-6)

    n_surf = np.where(is_biplane, 2.0, 1.0)
    f_n = 0.185 * (n_surf**2) - 0.775 * n_surf + 1.81
    p_voo = 50.0 * ee * f_n * (1.15 ** (-b_asa))

    df["pv"] = np.round(pv, 4)
    df["cp"] = np.round(cp, 4)
    df["ee"] = np.round(ee, 4)
    df["p_voo"] = np.round(p_voo, 4)

    # Derive normalized x_cg fraction from x_cg_m and MAC
    tr = afil_asa
    s_reta = pr_asa * b_asa * cr_asa
    s_afil = (1.0 - pr_asa) * 0.5 * (cr_asa + cp_asa) * b_asa
    s_tot = np.maximum(s_reta + s_afil, 1e-6)
    mac_afil = (2.0 / 3.0) * cr_asa * (1.0 + tr + tr**2) / np.maximum(1.0 + tr, 1e-6)
    mac = (s_afil * mac_afil + s_reta * cr_asa) / s_tot
    df["mac_asa"] = np.round(mac, 4)
    df["x_cg"] = np.round(np.clip(df["x_cg_m"].to_numpy(dtype=float) / np.maximum(mac, 1e-6), 0.05, 0.95), 4)

    # Ensure h_total matches physical definition when absent or NaN
    gap_series = df["gap"].fillna(0.0) if "gap" in df.columns else pd.Series(0.0, index=df.index)
    top_wing_z = np.where(is_biplane, df["z_asa"].to_numpy(dtype=float) + gap_series.to_numpy(dtype=float), df["z_asa"].to_numpy(dtype=float))
    z_sh_arr = df["z_sh"].fillna(0.4).to_numpy(dtype=float)
    default_h = np.maximum.reduce([np.full(len(df), 0.7058), top_wing_z, z_sh_arr])
    if "h_total" in df.columns:
        df["h_total"] = df["h_total"].fillna(pd.Series(default_h, index=df.index))
    else:
        df["h_total"] = default_h

    # Feasibility flag using single source of truth (Table 4.4 & MDO__FUNCAO_OBJETIVO.m)
    ar_sh_col = df["out_ar_sh"].fillna(df["ar_sh"]) if "ar_sh" in df else df["out_ar_sh"]
    df["ar_sh"] = ar_sh_col
    df["is_feasible"] = evaluate_constraints_df(df).astype(int)
    return df


def load_all_spreadsheets(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Read and unify all 20 Excel spreadsheets in TESTES_MDO/ and individuos.xlsx."""
    excel_files = sorted(glob.glob(str(raw_dir / "TESTES_MDO" / "*.xlsx")))
    ind_path = raw_dir / "individuos.xlsx"
    if ind_path.exists():
        excel_files.append(str(ind_path))

    frames: list[pd.DataFrame] = []
    for fpath in excel_files:
        meta = parse_file_metadata(fpath)
        raw_df = pd.read_excel(fpath)
        renamed = {}
        for col in raw_df.columns:
            col_str = str(col)
            if col_str in COLUMN_ALIASES:
                renamed[col] = COLUMN_ALIASES[col_str]
            elif col_str.strip() in COLUMN_ALIASES:
                renamed[col] = COLUMN_ALIASES[col_str.strip()]
        df = raw_df.rename(columns=renamed).copy()

        # Drop repeated header rows embedded inside spreadsheets
        df["mtow"] = pd.to_numeric(df["mtow"], errors="coerce")
        df = df.dropna(subset=["mtow", "b_asa", "cr_asa"]).copy()

        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        if "z_asa2" not in df.columns:
            df["z_asa2"] = np.nan
        if "gap" not in df.columns:
            df["gap"] = np.where(df["z_asa2"].notna(), df["z_asa2"] - df["z_asa"], 0.0)
        if "h_total" not in df.columns:
            df["h_total"] = np.maximum(df["z_asa"].fillna(0.2), df["z_sh"].fillna(0.4))
        if "ar_sh" not in df.columns and "out_ar_sh" in df.columns:
            df["ar_sh"] = df["out_ar_sh"]

        df["source_file"] = meta["source_file"]
        df["architecture"] = meta["architecture"]
        df["solver"] = meta["solver"]
        df["optimizer"] = meta["optimizer"]
        frames.append(df)

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.dropna(
        subset=[
            "mtow",
            "b_asa",
            "z_asa",
            "afil_asa",
            "cr_asa",
            "pr_asa",
            "inc_asa",
            "b_sh",
            "x_sh_ba",
            "z_sh",
            "afil_sh",
            "cr_sh",
            "pr_sh",
            "inc_sh",
            "cm_0",
            "cm_a",
            "me",
            "x_dec",
            "cl_max_voo",
        ]
    ).reset_index(drop=True)

    full_df = _vectorized_pv_and_pvoo(full_df)

    ordered_cols = [
        "source_file",
        "architecture",
        "solver",
        "optimizer",
        "is_feasible",
        "mtow",
        "pv",
        "cp",
        "ee",
        "p_voo",
        "objective_f",
        "penalty",
        "x_cg",
        "b_asa",
        "z_asa",
        "z_asa2",
        "gap",
        "afil_asa",
        "cr_asa",
        "pr_asa",
        "inc_asa",
        "b_sh",
        "x_sh_ba",
        "z_sh",
        "afil_sh",
        "cr_sh",
        "pr_sh",
        "inc_sh",
        "ar_asa",
        "ar_sh",
        "cm_0",
        "cm_a",
        "me",
        "h_total",
        "v_dec",
        "x_dec",
        "cl_max_solo",
        "cl_max_voo",
        "estol_av_solo",
        "estol_av_voo",
        "s_asa",
        "s_sh",
        "mac_asa",
        "lht",
    ]
    existing_cols = [c for c in ordered_cols if c in full_df.columns]
    return full_df[existing_cols]


def _tail_overlap(text: str, overlap_chars: int) -> str:
    """Return a clean word-aligned tail overlap of up to `overlap_chars` from `text`."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text.strip()
    start = len(text) - overlap_chars
    tail = text[start:]
    if start > 0 and not text[start - 1].isspace():
        ws_idx = next((i for i, ch in enumerate(tail) if ch.isspace()), -1)
        if ws_idx != -1:
            tail = tail[ws_idx + 1 :]
    return tail.strip()


def _split_oversized_text(text: str, max_chunk_chars: int) -> list[str]:
    """Split a single text unit larger than `max_chunk_chars` on word boundaries."""
    words = text.split()
    pieces: list[str] = []
    curr = ""
    for word in words:
        candidate = f"{curr} {word}".strip() if curr else word
        if len(candidate) <= max_chunk_chars:
            curr = candidate
        else:
            if curr:
                pieces.append(curr)
            # If a single word itself exceeds max_chunk_chars, keep it intact to guarantee progress.
            curr = word
    if curr:
        pieces.append(curr)
    return pieces


def chunk_report_pages(
    pages: list[str],
    *,
    max_chunk_chars: int = 750,
    overlap_chars: int = 120,
) -> list[dict[str, Any]]:
    """Split extracted report pages into section-tracked, requirement-indexed, overlapping chunks."""
    section_pattern = re.compile(r"^\s*(\d+(?:\.\d+)*)\s+([A-ZÀ-Ú][^\n\.]{2,70})$")
    req_pattern = re.compile(r"REQ-[A-Z]+-\d+|DG-\d+")
    footer_page_pattern = re.compile(r"Página:\s*(\d+)\s*de\s*\d+")

    current_section = "1 Introdução"
    chunks: list[dict[str, Any]] = []

    def emit(content: str, section: str, printed_page: int, sub_idx: int) -> int:
        cleaned = content.strip()
        if len(cleaned) < 45:
            return sub_idx
        reqs = sorted(set(req_pattern.findall(cleaned)))
        chunks.append(
            {
                "chunk_id": f"p{printed_page:02d}_c{sub_idx:02d}",
                "page": printed_page,
                "section": section,
                "requirement_ids": json.dumps(reqs, ensure_ascii=False),
                "content": cleaned,
            }
        )
        return sub_idx + 1

    for page_idx, page_text in enumerate(pages, start=1):
        footer_match = footer_page_pattern.search(page_text)
        printed_page = int(footer_match.group(1)) if footer_match else page_idx

        cleaned_lines: list[str] = []
        for line in page_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("Página:") or ". . . ." in stripped:
                continue
            cleaned_lines.append(stripped)

        if not cleaned_lines:
            continue

        buffer = ""
        sub_idx = 1

        for line in cleaned_lines:
            sec_match = section_pattern.match(line)
            if sec_match:
                if buffer:
                    sub_idx = emit(buffer, current_section, printed_page, sub_idx)
                current_section = f"{sec_match.group(1)} {sec_match.group(2).strip()}"
                buffer = line
                continue

            units = (
                _split_oversized_text(line, max_chunk_chars)
                if len(line) > max_chunk_chars
                else [line]
            )
            for unit in units:
                candidate = f"{buffer}\n{unit}".strip() if buffer else unit
                if len(candidate) <= max_chunk_chars:
                    buffer = candidate
                    continue

                if len(buffer) >= 45:
                    sub_idx = emit(buffer, current_section, printed_page, sub_idx)
                    max_overlap = min(overlap_chars, max(max_chunk_chars - len(unit) - 1, 0))
                    overlap = _tail_overlap(buffer, max_overlap)
                    buffer = f"{overlap}\n{unit}".strip() if overlap else unit
                else:
                    buffer = candidate[:max_chunk_chars]

        if buffer:
            emit(buffer, current_section, printed_page, sub_idx)

    return chunks


def extract_and_chunk_pdf_report(
    pdf_path: Path = DEFAULT_RAW_DIR / "Relatorio_de_Projeto_Conceitual_Preliminar_e_Integracao_2026.pdf",
) -> list[dict[str, Any]]:
    """Extract text per page from the 2026 Report PDF and split into section-and-requirement-indexed chunks."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Report PDF not found at {pdf_path}")

    raw_text = subprocess.check_output(["pdftotext", "-layout", str(pdf_path), "-"], text=True)
    return chunk_report_pages(raw_text.split("\x0c"))


def build_database(
    db_path: Path = DEFAULT_DB_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> dict[str, Any]:
    """Build SQLite database with mdo_evaluations and doc_chunks tables + indexes."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    df = load_all_spreadsheets(raw_dir=raw_dir)
    chunks = extract_and_chunk_report_safe(raw_dir=raw_dir)

    with sqlite3.connect(db_path) as conn:
        df.to_sql("mdo_evaluations", conn, if_exists="replace", index=False)
        chunks_df = pd.DataFrame(chunks)
        chunks_df.to_sql("doc_chunks", conn, if_exists="replace", index=False)

        cur = conn.cursor()
        cur.execute("CREATE INDEX IF NOT EXISTS idx_eval_arch_solver ON mdo_evaluations(architecture, solver, is_feasible)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_eval_pvoo ON mdo_evaluations(p_voo DESC)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_eval_mtow ON mdo_evaluations(mtow DESC)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_doc_page ON doc_chunks(page)")
        conn.commit()

    summary = {
        "total_evaluations": int(len(df)),
        "feasible_evaluations": int(df["is_feasible"].sum()),
        "by_architecture": {str(k): int(v) for k, v in df["architecture"].value_counts().items()},
        "by_solver": {str(k): int(v) for k, v in df["solver"].value_counts().items()},
        "by_optimizer": {str(k): int(v) for k, v in df["optimizer"].value_counts().items()},
        "total_doc_chunks": len(chunks),
        "db_path": str(db_path),
    }
    return summary


def extract_and_chunk_report_safe(raw_dir: Path = DEFAULT_RAW_DIR) -> list[dict[str, Any]]:
    """Extract PDF report chunks directly from Relatório 2026 without synthetic chunks."""
    pdf_path = raw_dir / "Relatorio_de_Projeto_Conceitual_Preliminar_e_Integracao_2026.pdf"
    return extract_and_chunk_pdf_report(pdf_path)
