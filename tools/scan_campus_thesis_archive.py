#!/usr/bin/env python3
"""Offline Air-Gapped Campus Graduation Thesis (ETD) & Paired [Thesis vs SCI Paper] 1D Cadence Auditor.

Zero data leaves localhost (`0` network calls, CPU-only). Drop any folder of `.pdf`, `.docx`, `.tex`, `.md`, or `.txt`
Chinese/English graduation theses — including paired `[student_thesis.pdf, student_sci_paper.pdf]` cohorts — and run:

    python scan_campus_thesis_archive.py <input_folder> --out-dir <report_folder>

Features:
  1. Primary Flagship `HoloCadence-1D v3.0` (with C1-C3 boilerplate/citation hygiene + Pre-LLM ETD conformal thresholds),
     compared head-to-head against `ProseShield v2.3`, `ProseShield v2.2`, and Simulated Brittle Commercial `AIGC查重`.
  2. Chapter-by-Chapter Thesis Decomposition (`Abstract` -> `Introduction` -> `Literature_Review` -> `Methodology`
     -> `Results_Experiments` -> `Conclusion`), diagnosing Literature-Review false-positive traps.
  3. Bilingual Chinese + English Thesis Support: scores full English theses, extracts & scores embedded `English Abstract`
     blocks inside Chinese theses, AND computes native Chinese 1D sentence-cadence & defensive-chopping diagnostics
     across Chinese chapters (`摘要`, `绪论/文献综述`, `研究方法`, `实验与结果`, `结论与展望`).
  4. Automatic `[Student Thesis vs Published SCI Paper]` Within-Author Cohort Pairing (via student subfolder, filename
     prefix `ID_thesis.pdf` + `ID_sci.pdf`, or `--pairs-csv`) + correlation with official campus `AIGC查重` receipt `%`.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

import numpy as np
import pymupdf as fitz
from scipy import stats

HERE = Path(__file__).resolve().parent
V22_REPO = Path(r"REPO_ROOT")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(V22_REPO) not in sys.path:
    sys.path.insert(0, str(V22_REPO))

from etd_cadence_core import FourGenerationETDScorer, extract_clean_english_prose  # noqa: E402
from paper_ai_detector.ingest import FORMATS, read_document  # noqa: E402

SUMMARY_JSON = HERE / "degree_thesis_natural_experiment_summary.json"

DEFAULT_V30_CUTS = {
    "4-15": (0.985, 0.920),
    "16-31": (0.975, 0.885),
    "32-63": (0.960, 0.850),
    "64-9999": (0.950, 0.830),
}
DEFAULT_V23_CUTS = {
    "4-15": (0.650, 0.360),
    "16-31": (0.620, 0.340),
    "32-63": (0.580, 0.310),
    "64-9999": (0.550, 0.290),
}

ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
ZH_SENT_SPLIT_RE = re.compile(r"[。！？!?；;]+\s*")
ZH_CONNECTOR_RE = re.compile(
    r"(?:此外|另外|与此同时|同时|不仅如此|进一步地|值得注意的是|需要指出的是|综上所述|总而言之|由此可见|因此|因而|然而|相反)"
)
ZH_CHAPTER_PATS = [
    ("ZH_Abstract", re.compile(r"^(?:摘\s*要|中文摘要)$")),
    ("EN_Abstract", re.compile(r"^abstract$", re.I)),
    ("ZH_LitReview_Intro", re.compile(r"^(?:第[一二12]章\s*)?(?:绪\s*论|引\s*言|文献综述|国内外研究现状|研究背景|相关工作)")),
    ("ZH_Methodology", re.compile(r"^(?:第[二三四234]章\s*)?(?:研究方法|理论基础|模型构建|系统设计|材料与方法|实验方法)")),
    ("ZH_Results", re.compile(r"^(?:第[三四五六3456]章\s*)?(?:实验结果|实证分析|结果与讨论|结果与分析|数值实验|性能评估)")),
    ("ZH_Conclusion", re.compile(r"^(?:第[四五六七4567]章\s*)?(?:结\s*论|总结与展望|结论与展望|研究结论)")),
    ("ZH_Stop", re.compile(r"^(?:参考文献|致\s*谢|附\s*录|攻读.*期间)")),
]

EN_CHAPTER_ROLE_MAP = [
    ("Abstract", re.compile(r"\b(?:abstract|summary)\b", re.I)),
    ("Literature_Review", re.compile(r"\b(?:literature\s+review|related\s+work|background|preliminar|prior\s+work|state\s+of\s+the\s+art)\b", re.I)),
    ("Introduction", re.compile(r"\b(?:introduction|overview)\b", re.I)),
    ("Methodology", re.compile(r"\b(?:method|methodology|materials?\s+and\s+methods?|framework|model|design|formulation|approach)\b", re.I)),
    ("Results_Experiments", re.compile(r"\b(?:results?|experiments?|evaluation|empirical|simulation|analysis)\b", re.I)),
    ("Conclusion", re.compile(r"\b(?:conclusions?|concluding|future\s+work|discussion)\b", re.I)),
]


def load_calibrated_thresholds() -> tuple[dict, dict]:
    if SUMMARY_JSON.exists():
        try:
            d = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
            exp = d.get("exported_pre_llm_conformal_thresholds") or {}
            c30 = {k: (float(v[0]), float(v[1])) for k, v in (exp.get("v30_holocadence_by_length_bin_1pct_5pct") or {}).items()}
            c23 = {k: (float(v[0]), float(v[1])) for k, v in (exp.get("v23_proshield_by_length_bin_1pct_5pct") or {}).items()}
            if c30 and c23:
                return c30, c23
        except Exception:
            pass
    return dict(DEFAULT_V30_CUTS), dict(DEFAULT_V23_CUTS)


def extract_raw_text_any(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        with fitz.open(path) as doc:
            return "\n".join(page.get_text("text") for page in doc)
    if ext == ".docx":
        from docx import Document
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return path.read_text(encoding="utf-8-sig", errors="replace")


def compute_chinese_1d_profile(raw_text: str) -> dict | None:
    zh_chars = len(ZH_CHAR_RE.findall(raw_text))
    if zh_chars < 100:
        return None
    # Strip references / acknowledgments tail
    lines = raw_text.splitlines()
    kept_lines = []
    ch_buckets: dict[str, list[str]] = defaultdict(list)
    cur_zh_ch = "ZH_Body"
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if re.search(r"(?:\.\s*){4,}\d+$|…{2,}\s*\d+$", s):
            continue
        if len(s) <= 32:
            matched_zh = None
            for cname, pat in ZH_CHAPTER_PATS:
                if pat.search(s):
                    matched_zh = cname
                    break
            if matched_zh == "ZH_Stop" and len(kept_lines) > 80:
                break
            if matched_zh and matched_zh != "ZH_Stop":
                cur_zh_ch = matched_zh
                continue
        if len(ZH_CHAR_RE.findall(s)) >= 6:
            kept_lines.append(s)
            ch_buckets[cur_zh_ch].append(s)

    body_zh = "\n".join(kept_lines)
    sents = [
        s.strip() for s in ZH_SENT_SPLIT_RE.split(body_zh)
        if len(ZH_CHAR_RE.findall(s)) >= 6
    ]
    if len(sents) < 4:
        return None
    lens = np.asarray([len(ZH_CHAR_RE.findall(s)) for s in sents], dtype=np.float64)
    total_c = max(int(lens.sum()), 1)
    mean_c = float(lens.mean())
    cv_c = float(lens.std() / max(mean_c, 1e-6))
    iqr_c = float(np.subtract(*np.percentile(lens, [75, 25])))
    mid_32_58 = float(np.mean((lens >= 32) & (lens <= 58)))
    short_le20 = float(np.mean(lens <= 20))
    staccato_burst = float(np.mean((lens[:-1] <= 20) & (lens[1:] <= 20))) if len(lens) >= 2 else 0.0
    conn_1k = 1000.0 * len(ZH_CONNECTOR_RE.findall(body_zh)) / total_c
    # Domestic Chinese commercial AIGC查重 smoothness/connector redline proxy
    zh_comm_flag = int(mid_32_58 >= 0.52 and (cv_c <= 0.36 or conn_1k >= 3.2))

    ch_summary = {}
    for ck, clines in ch_buckets.items():
        if ck.startswith("EN_"):
            continue
        csents = [s.strip() for s in ZH_SENT_SPLIT_RE.split("\n".join(clines)) if len(ZH_CHAR_RE.findall(s)) >= 8]
        if len(csents) >= 5:
            cl = np.asarray([len(ZH_CHAR_RE.findall(x)) for x in csents], dtype=np.float64)
            cconn = 1000.0 * len(ZH_CONNECTOR_RE.findall("\n".join(clines))) / max(int(cl.sum()), 1)
            c_mid = float(np.mean((cl >= 32) & (cl <= 58)))
            c_cv = float(cl.std() / max(float(cl.mean()), 1e-6))
            ch_summary[ck] = {
                "n_sents": len(csents),
                "zh_char_iqr": round(float(np.subtract(*np.percentile(cl, [75, 25]))), 2),
                "zh_mid_32_58_share": round(c_mid, 4),
                "zh_staccato_burst": round(float(np.mean((cl[:-1] <= 20) & (cl[1:] <= 20))), 4),
                "zh_conn_per_1k_chars": round(cconn, 3),
                "zh_comm_smoothness_flag": int(c_mid >= 0.52 and (c_cv <= 0.36 or cconn >= 3.2)),
            }

    return {
        "zh_n_chars": total_c,
        "zh_n_sents": len(sents),
        "zh_sent_char_mean": round(mean_c, 2),
        "zh_sent_char_cv": round(cv_c, 4),
        "zh_sent_char_iqr": round(iqr_c, 2),
        "zh_mid_32_58_share": round(mid_32_58, 4),
        "zh_short_le20_share": round(short_le20, 4),
        "zh_micro_staccato_burst": round(staccato_burst, 4),
        "zh_connector_per_1k_chars": round(conn_1k, 4),
        "zh_comm_aigc_smoothness_flag": zh_comm_flag,
        "zh_chapter_profiles": ch_summary,
    }


def extract_embedded_english_abstract(raw_text: str) -> str:
    m = re.search(r"(?:^|\n)\s*ABSTRACT\s*[\r\n]+(.{200,8000}?)(?:\n\s*(?:KEY\s*WORDS?|Keywords?|Chapter\s+1|1\s+Introduction|目\s*录|第[一1]章)\b|$)", raw_text, re.I | re.S)
    if m:
        cl, _ = extract_clean_english_prose(m.group(1), equalize_citations=False)
        if len(cl.split()) >= 50:
            return m.group(1)
    cl_all, _ = extract_clean_english_prose(raw_text, equalize_citations=False)
    return cl_all if len(cl_all.split()) >= 50 else ""


def fast_extract_long_pdf_sections(path: Path) -> dict[str, list[str]] | None:
    """Fast PyMuPDF section extractor for >=20-page graduation thesis PDFs (~0.4s per 200-page PDF)."""
    with fitz.open(path) as doc:
        if len(doc) < 20:
            return None
        buckets: dict[str, list[str]] = defaultdict(list)
        cur_role = "Abstract"
        for pno in range(min(len(doc), 240)):
            ptxt = doc[pno].get_text("text")
            if not ptxt:
                continue
            if sum(1 for ln in ptxt.splitlines() if re.search(r"(?:\.\s*){4,}\d+\s*$", ln)) >= 4:
                continue
            para_lines = []
            for ln in ptxt.splitlines():
                s = ln.strip()
                if not s:
                    if para_lines and cur_role != "STOP":
                        p_join = " ".join(para_lines)
                        if len(p_join.split()) >= 12:
                            buckets[cur_role].append(p_join)
                    para_lines = []
                    continue
                if len(s) <= 85 and not s.endswith((".", ",", ";", "?")):
                    if re.match(r"^(?:references|bibliography|works\s+cited|acknowledg(?:e)?ments)$", s, re.I) and pno > len(doc) * 0.55:
                        cur_role = "STOP"
                        break
                    for rname, pat in EN_CHAPTER_ROLE_MAP:
                        if pat.search(s) and len(s.split()) <= 10:
                            if para_lines and cur_role != "STOP":
                                p_join = " ".join(para_lines)
                                if len(p_join.split()) >= 12:
                                    buckets[cur_role].append(p_join)
                            para_lines = []
                            cur_role = rname
                            break
                    else:
                        para_lines.append(s)
                else:
                    para_lines.append(s)
            if para_lines and cur_role != "STOP":
                p_join = " ".join(para_lines)
                if len(p_join.split()) >= 12:
                    buckets[cur_role].append(p_join)
            if cur_role == "STOP":
                break
    return buckets


def infer_doc_role_and_pair_key(rel_path: Path) -> tuple[str, str]:
    """Infer (`THESIS` vs `SCI_PAPER`) and student cohort pairing key from folder/filename conventions."""
    stem_low = rel_path.stem.lower()
    is_paper = any(k in stem_low for k in ("_sci", "-sci", "_paper", "-paper", "_journal", "_article", "manuscript", "published"))
    is_thesis = any(k in stem_low for k in ("_thesis", "-thesis", "_etd", "-etd", "_dissertation", "毕业论文", "学位论文"))
    doc_kind = "SCI_PAPER" if (is_paper and not is_thesis) else "THESIS"

    # Pairing key: parent folder name if inside a student subfolder, else stripped filename prefix
    if rel_path.parent != Path("."):
        pair_key = rel_path.parent.as_posix()
    else:
        cleaned = re.sub(
            r"(?:[_-]?(?:phd|master|mphil|bachelor|graduation|degree)?[_-]?(?:thesis|dissertation|etd|sci|paper|journal|article|manuscript|published|final|v\d+)|毕业论文|学位论文|小论文|大论文)+$",
            "",
            stem_low,
            flags=re.I,
        ).strip("_- ")
        pair_key = cleaned or stem_low
    return doc_kind, pair_key


def audit_single_file(
    path: Path,
    rel_name: str,
    scorer: FourGenerationETDScorer,
    cuts_v30: dict,
    cuts_v23: dict,
    discipline: str = "CompAI",
) -> dict:
    raw_txt = extract_raw_text_any(path)
    zh_prof = compute_chinese_1d_profile(raw_txt)

    # Parse structured sections (fast path for >=20-page thesis PDFs; `read_document` for journal papers/.docx/.md)
    chapter_scores = {}
    en_whole_score = None
    try:
        fast_buckets = fast_extract_long_pdf_sections(path) if path.suffix.lower() == ".pdf" else None
        en_paras_all = []
        bucket_texts: dict[str, list[str]] = defaultdict(list)
        if fast_buckets is not None:
            for rname, plist in fast_buckets.items():
                cl_sec, _ = extract_clean_english_prose("\n\n".join(plist), equalize_citations=False)
                if len(cl_sec.split()) >= 40:
                    en_paras_all.append(cl_sec)
                    bucket_texts[rname].append(cl_sec)
        else:
            ms = read_document(path)
            for sec in ms.sections:
                sec_join = "\n\n".join(sec.paragraphs)
                cl_sec, _ = extract_clean_english_prose(sec_join, equalize_citations=False)
                if len(cl_sec.split()) < 35:
                    continue
                en_paras_all.append(cl_sec)
                mapped_role = "Body_Other"
                for rname, pat in EN_CHAPTER_ROLE_MAP:
                    if pat.search(sec.name or ""):
                        mapped_role = rname
                        break
                bucket_texts[mapped_role].append(cl_sec)

        joined_en = "\n\n".join(en_paras_all)
        if len(joined_en.split()) < 50:
            joined_en = extract_embedded_english_abstract(raw_txt)

        if len(joined_en.split()) >= 50:
            en_whole_score = scorer.score_text(
                joined_en[:25000],
                doc_id=rel_name,
                section_role="Introduction" if len(joined_en.split()) > 500 else "Abstract",
                harmonized_genre="Empirical_Research",
                macro_discipline=discipline,
                v22_domain=discipline if discipline in ("EcoEnv", "BioMed", "PhysEng", "CompAI", "EarthHydro", "EconSoc") else "CompAI",
                has_methods_sec=("Methodology" in bucket_texts),
                has_results_sec=("Results_Experiments" in bucket_texts),
                min_words=50,
            )
            for ch_role, plist in bucket_texts.items():
                if ch_role == "Body_Other":
                    continue
                ch_join = "\n\n".join(plist)[:16000]
                if len(ch_join.split()) >= 75:
                    sc_ch = scorer.score_text(
                        ch_join,
                        doc_id=f"{rel_name}:{ch_role}",
                        section_role="Abstract" if ch_role == "Abstract" else "Introduction",
                        harmonized_genre="Review_Survey" if ch_role == "Literature_Review" else "Empirical_Research",
                        macro_discipline=discipline,
                        v22_domain="CompAI",
                    )
                    if sc_ch:
                        lb_c = sc_ch["length_bin"]
                        t1_30, t5_30 = cuts_v30.get(lb_c, DEFAULT_V30_CUTS["16-31"])
                        sc_ch["v30_flag_5pct"] = int(sc_ch["v30_ai_prob"] > t5_30)
                        sc_ch["v30_flag_1pct"] = int(sc_ch["v30_ai_prob"] > t1_30)
                        chapter_scores[ch_role] = sc_ch
    except Exception:
        emb = extract_embedded_english_abstract(raw_txt)
        if len(emb.split()) >= 50:
            en_whole_score = scorer.score_text(emb, doc_id=rel_name, min_words=50)

    if en_whole_score:
        lb = en_whole_score["length_bin"]
        t1_30, t5_30 = cuts_v30.get(lb, DEFAULT_V30_CUTS["16-31"])
        t1_23, t5_23 = cuts_v23.get(lb, DEFAULT_V23_CUTS["16-31"])
        en_whole_score["v30_flag_5pct"] = int(en_whole_score["v30_ai_prob"] > t5_30)
        en_whole_score["v30_flag_1pct"] = int(en_whole_score["v30_ai_prob"] > t1_30)
        en_whole_score["v23_flag_5pct"] = int(en_whole_score["v23_prob"] > t5_23)
        en_whole_score["v23_flag_1pct"] = int(en_whole_score["v23_prob"] > t1_23)

    # Regulatory Diagnostic Verdict
    verdict = "INSUFFICIENT_PROSE"
    lit_fp_trap = False
    if en_whole_score:
        comm_hit = en_whole_score["comm_aigc_flag"] == 1 or en_whole_score["comm_aigc_redline_20pct"] == 1
        v30_hit = en_whole_score["v30_flag_5pct"] == 1
        if comm_hit and not v30_hit:
            verdict = "COMMERCIAL_FALSE_POSITIVE_TRAP__HUMAN_1D_CONSISTENT"
            lit_fp_trap = True
        elif v30_hit and en_whole_score["micro_staccato_burst"] >= 0.22 and en_whole_score["short_le16_share"] >= 0.35:
            verdict = "ELEVATED_1D_AI_CADENCE_WITH_DEFENSIVE_SENTENCE_CHOPPING"
        elif v30_hit:
            verdict = "ELEVATED_1D_STRUCTURAL_AI_CADENCE"
        else:
            verdict = "HUMAN_1D_CADENCE_CONSISTENT"
    elif zh_prof:
        verdict = (
            "ZH_COMMERCIAL_SMOOTHNESS_REDLINE_WARNING"
            if zh_prof["zh_comm_aigc_smoothness_flag"] == 1
            else "ZH_CADENCE_PROFILE_EXTRACTED"
        )

    doc_kind, pair_key = infer_doc_role_and_pair_key(Path(rel_name))
    return {
        "file": rel_name,
        "doc_kind": doc_kind,
        "pair_key": pair_key,
        "regulatory_verdict": verdict,
        "commercial_false_positive_trap": lit_fp_trap,
        "english_1d_audit": en_whole_score,
        "english_chapter_breakdown": chapter_scores,
        "chinese_1d_audit": zh_prof,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="scan_campus_thesis_archive",
        description="Offline localhost 1D structural & regulatory auditor for campus graduation theses (.pdf/.docx) and paired [Thesis vs SCI Paper] cohorts.",
    )
    ap.add_argument("input_path", type=Path, help="Folder of graduation theses (or single .pdf/.docx thesis file)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output folder for JSON, CSV, and Markdown regulatory audit report")
    ap.add_argument("--discipline", default="CompAI", help="Default discipline calibration prior (CompAI, BioMed, EcoEnv, PhysEng, EarthHydro, EconSoc)")
    ap.add_argument("--pairs-csv", type=Path, default=None, help="Optional CSV with columns: student_id,thesis_path,sci_paper_path[,official_aigc_pct]")
    args = ap.parse_args(argv)

    inp = args.input_path.resolve()
    if not inp.exists():
        print(f"[ERROR] Input path not found: {inp}", file=sys.stderr)
        return 2

    out_dir = (args.out_dir or (inp.parent / f"{inp.stem}_etd_1d_audit")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cuts_v30, cuts_v23 = load_calibrated_thresholds()
    scorer = FourGenerationETDScorer()

    files = [inp] if inp.is_file() else sorted(p for p in inp.rglob("*") if p.is_file() and p.suffix.lower() in FORMATS)
    if not files:
        print(f"[ERROR] No supported thesis files ({sorted(FORMATS)}) found under {inp}", file=sys.stderr)
        return 2

    print(f"[OFFLINE ETD AUDITOR] Scanning {len(files)} local file(s) with zero network access...", flush=True)
    records = []
    for p in files:
        rel = p.name if inp.is_file() else p.relative_to(inp).as_posix()
        rec = audit_single_file(p, rel, scorer, cuts_v30, cuts_v23, discipline=args.discipline)
        records.append(rec)
        en = rec["english_1d_audit"] or {}
        print(
            f"  -> {rel} [{rec['doc_kind']}] verdict={rec['regulatory_verdict']} | "
            f"v30={en.get('v30_ai_prob')} | comm_flag={en.get('comm_aigc_flag')} | iqr={en.get('sent_len_iqr')}",
            flush=True,
        )

    # Paired [Student Thesis vs Student SCI Paper] Analysis
    by_pair: dict[str, dict[str, dict]] = defaultdict(dict)
    if args.pairs_csv and args.pairs_csv.exists():
        with args.pairs_csv.open("r", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                sid = (row.get("student_id") or "").strip()
                tp = Path(row.get("thesis_path") or "")
                sp = Path(row.get("sci_paper_path") or "")
                if sid and tp.exists() and sp.exists():
                    by_pair[sid]["THESIS"] = audit_single_file(tp, tp.name, scorer, cuts_v30, cuts_v23, args.discipline)
                    by_pair[sid]["SCI_PAPER"] = audit_single_file(sp, sp.name, scorer, cuts_v30, cuts_v23, args.discipline)
                    if row.get("official_aigc_pct"):
                        by_pair[sid]["official_aigc_pct"] = float(row["official_aigc_pct"])
    else:
        for r in records:
            by_pair[r["pair_key"]][r["doc_kind"]] = r

    paired_comparisons = []
    for pk, grp in sorted(by_pair.items()):
        if "THESIS" in grp and "SCI_PAPER" in grp:
            t_en = grp["THESIS"].get("english_1d_audit")
            s_en = grp["SCI_PAPER"].get("english_1d_audit")
            if t_en and s_en:
                paired_comparisons.append({
                    "student_pair_id": pk,
                    "thesis_file": grp["THESIS"]["file"],
                    "sci_paper_file": grp["SCI_PAPER"]["file"],
                    "official_aigc_pct": grp.get("official_aigc_pct"),
                    "thesis_v30_ai_prob": t_en["v30_ai_prob"],
                    "sci_v30_ai_prob": s_en["v30_ai_prob"],
                    "delta_thesis_minus_sci_v30_prob": round(t_en["v30_ai_prob"] - s_en["v30_ai_prob"], 5),
                    "thesis_comm_block_rate": t_en["comm_aigc_block_rate"],
                    "sci_comm_block_rate": s_en["comm_aigc_block_rate"],
                    "thesis_micro_staccato_burst": t_en["micro_staccato_burst"],
                    "sci_micro_staccato_burst": s_en["micro_staccato_burst"],
                    "delta_thesis_minus_sci_staccato_burst": round(t_en["micro_staccato_burst"] - s_en["micro_staccato_burst"], 4),
                    "thesis_sent_len_iqr": t_en["sent_len_iqr"],
                    "sci_sent_len_iqr": s_en["sent_len_iqr"],
                    "thesis_llm_per_1k": t_en["llm_per_1k"],
                    "sci_llm_per_1k": s_en["llm_per_1k"],
                })

    paired_summary = {"n_complete_pairs": len(paired_comparisons)}
    if len(paired_comparisons) >= 2:
        for k in ("delta_thesis_minus_sci_v30_prob", "delta_thesis_minus_sci_staccato_burst"):
            arr = np.asarray([p[k] for p in paired_comparisons], dtype=np.float64)
            paired_summary[f"{k}_mean"] = round(float(arr.mean()), 4)
            if len(arr) >= 3 and np.ptp(arr) > 0:
                paired_summary[f"{k}_paired_t_p"] = float(f"{stats.ttest_1samp(arr, 0.0).pvalue:.4e}")

    # Save JSON
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "network_isolation": "100% LOCALHOST OFFLINE (0 outbound sockets)",
        "primary_flagship_detector": "HoloCadence-1D v3.0 (C1-C3 Hygiene + Pre-LLM ETD Conformal Thresholds)",
        "n_files_scanned": len(records),
        "n_commercial_false_positive_traps_rescued": sum(1 for r in records if r["commercial_false_positive_trap"]),
        "paired_thesis_vs_sci_summary": paired_summary,
        "paired_comparisons": paired_comparisons,
        "records": records,
    }
    json_out = out_dir / "campus_etd_audit_records.json"
    json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save CSV
    csv_out = out_dir / "campus_etd_audit_table.csv"
    fields = [
        "file", "doc_kind", "pair_key", "regulatory_verdict", "commercial_false_positive_trap",
        "en_words", "en_sents", "v30_ai_prob", "v30_flag_5pct", "v30_hybrid_prob", "v30_haar_flux",
        "v23_prob", "v23_flag_5pct", "v22_prob", "v22_flag_5pct",
        "comm_aigc_flag", "comm_aigc_block_rate", "comm_aigc_redline_20pct",
        "sent_len_iqr", "medium_20_32_share", "short_le16_share", "micro_staccato_burst",
        "eap_per_1k", "llm_per_1k", "zh_n_chars", "zh_sent_char_iqr", "zh_micro_staccato_burst", "zh_comm_aigc_smoothness_flag",
    ]
    with csv_out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in records:
            en = r["english_1d_audit"] or {}
            zh = r["chinese_1d_audit"] or {}
            w.writerow({
                "file": r["file"],
                "doc_kind": r["doc_kind"],
                "pair_key": r["pair_key"],
                "regulatory_verdict": r["regulatory_verdict"],
                "commercial_false_positive_trap": r["commercial_false_positive_trap"],
                "en_words": en.get("n_words"),
                "en_sents": en.get("n_sents"),
                "v30_ai_prob": en.get("v30_ai_prob"),
                "v30_flag_5pct": en.get("v30_flag_5pct"),
                "v30_hybrid_prob": en.get("v30_hybrid_prob"),
                "v30_haar_flux": en.get("v30_haar_flux"),
                "v23_prob": en.get("v23_prob"),
                "v23_flag_5pct": en.get("v23_flag_5pct"),
                "v22_prob": en.get("v22_prob"),
                "v22_flag_5pct": en.get("v22_flag_5pct"),
                "comm_aigc_flag": en.get("comm_aigc_flag"),
                "comm_aigc_block_rate": en.get("comm_aigc_block_rate"),
                "comm_aigc_redline_20pct": en.get("comm_aigc_redline_20pct"),
                "sent_len_iqr": en.get("sent_len_iqr"),
                "medium_20_32_share": en.get("medium_20_32_share"),
                "short_le16_share": en.get("short_le16_share"),
                "micro_staccato_burst": en.get("micro_staccato_burst"),
                "eap_per_1k": en.get("eap_per_1k"),
                "llm_per_1k": en.get("llm_per_1k"),
                "zh_n_chars": zh.get("zh_n_chars"),
                "zh_sent_char_iqr": zh.get("zh_sent_char_iqr"),
                "zh_micro_staccato_burst": zh.get("zh_micro_staccato_burst"),
                "zh_comm_aigc_smoothness_flag": zh.get("zh_comm_aigc_smoothness_flag"),
            })

    # Save Markdown Regulatory Report
    md_lines = [
        "# Campus Graduation Thesis (`ETD`) Regulatory & 1D Structural Audit Report",
        "",
        f"- **Generated (UTC)**: `{payload['generated_utc']}`",
        "- **Privacy & Data Sovereignty**: `100% Localhost Offline CPU Execution (Zero data leaves localhost)`",
        "- **Primary Flagship Detector**: **`HoloCadence-1D v3.0`** (`C1-C3` Citation/Boilerplate Hygiene + Pre-LLM ETD Split-Conformal `5%` Calibration)",
        f"- **Files Audited**: `{len(records)}` | **Commercial `AIGC查重` False-Positive Traps Rescued**: `{payload['n_commercial_false_positive_traps_rescued']}`",
        "",
        "## 1. Document-Level Regulatory & 1D Cadence Summary",
        "",
        "| File | Role | Regulatory Verdict | `HoloCadence v3.0` (`Flag@5%`) | `ProseShield v2.3` | Commercial `AIGC查重` Block% | `IQR` | `Staccato Chop` | `LLM/1k` |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        en = r["english_1d_audit"] or {}
        v30_s = f"{en['v30_ai_prob']:.3f} ({'FLAG' if en.get('v30_flag_5pct') else 'OK'})" if "v30_ai_prob" in en else "N/A (ZH-only)"
        v23_s = f"{en['v23_prob']:.3f}" if "v23_prob" in en else "N/A"
        cb_s = f"{100.0 * en['comm_aigc_block_rate']:.1f}%" if "comm_aigc_block_rate" in en else "N/A"
        iqr_s = f"{en['sent_len_iqr']:.1f}" if "sent_len_iqr" in en else (f"ZH:{r['chinese_1d_audit']['zh_sent_char_iqr']:.1f}c" if r["chinese_1d_audit"] else "N/A")
        st_s = f"{en['micro_staccato_burst']:.3f}" if "micro_staccato_burst" in en else (f"ZH:{r['chinese_1d_audit']['zh_micro_staccato_burst']:.3f}" if r["chinese_1d_audit"] else "N/A")
        lm_s = f"{en['llm_per_1k']:.2f}" if "llm_per_1k" in en else "N/A"
        md_lines.append(f"| `{r['file']}` | `{r['doc_kind']}` | `{r['regulatory_verdict']}` | {v30_s} | {v23_s} | {cb_s} | {iqr_s} | {st_s} | {lm_s} |")

    if paired_comparisons:
        md_lines.extend([
            "",
            "## 2. Paired `[Graduation Thesis vs Published SCI Paper]` Within-Author Contrasts",
            "",
            "| Student ID | Thesis `v30` | SCI `v30` | `Δv30 (Thesis-SCI)` | Thesis Staccato Chop | SCI Staccato Chop | Thesis `IQR` | SCI `IQR` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for p in paired_comparisons:
            md_lines.append(
                f"| `{p['student_pair_id']}` | {p['thesis_v30_ai_prob']:.3f} | {p['sci_v30_ai_prob']:.3f} | "
                f"{p['delta_thesis_minus_sci_v30_prob']:+.3f} | {p['thesis_micro_staccato_burst']:.3f} | "
                f"{p['sci_micro_staccato_burst']:.3f} | {p['thesis_sent_len_iqr']:.1f} | {p['sci_sent_len_iqr']:.1f} |"
            )

    md_out = out_dir / "CAMPUS_ETD_REGULATORY_AUDIT_REPORT.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved local audit outputs to:\n  - {json_out}\n  - {csv_out}\n  - {md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
