"""Core 1D Cadence, C1-C3 Hygiene, and 4-Detector Scoring Engine for Archived Degree Theses (ETD).

Evaluates every degree thesis (abstract or full-text chapter) across:
  1. Flagship `HoloCadence-1D v3.0` (`holocadence_v30_holocadence_1d_fold0.pt` + C1-C3 hygiene + conformal thresholds)
  2. `ProseShield v2.3` (`proshield_v23_100k_production.pkl` genre-calibrated residual)
  3. `ProseShield v2.2` (`github_release_paper_ai_detector` frozen router)
  4. Simulated Brittle Commercial `AIGC查重` Gate (`medium_20_32_share >= 0.50` AND (`sent_len_cv <= 0.36` OR `eap_per_1k >= 2.2`))
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import html
import math
from pathlib import Path
import pickle
import re
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=UserWarning)

ROOT_WS = Path(r"REPO_ROOT")
V22_REPO = ROOT_WS / "github_release_paper_ai_detector"
WEIGHTS_DIR = ROOT_WS / "paper7c_greater_china_science_20261208" / "40_spark_100k_results" / "trained_weights"
V23_PKL_PATH = WEIGHTS_DIR / "proshield_v23_100k_production.pkl"
V30_PT_PATH = WEIGHTS_DIR / "holocadence_v30_holocadence_1d_fold0.pt"

if str(V22_REPO) not in sys.path:
    sys.path.insert(0, str(V22_REPO))

from paper_ai_detector.engine import Detector, length_bin, page_features, paragraph_metrics  # noqa: E402
from paper_ai_detector.ingest import Manuscript, Section  # noqa: E402
from artifacts.prose_shield import rhythm_features as rf  # noqa: E402

# --- HoloCadence-1D v3.0 constants & regexes (exact match to spark_holocadence_1d_arena_v30.py) ---
VOCAB_SIZE = 48
MAX_SENTS_FT = 48
MAX_TOKS_FT = 48

TOKEN_RE = re.compile(
    r"\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]"
    r"|\(\s*[A-Z][A-Za-z'-]+(?:\s+et\s+al\.?)?\s*,\s*(?:19|20)\d{2}[a-z]?\s*\)"
    r"|\b\d+(?:\.\d+)?%?"
    r"|[A-Za-z]+(?:'[A-Za-z]+)?"
    r"|[,;:—–().?!-]"
)
SENT_SPLIT_RE = re.compile(r"(?<=[.?!])\s+(?=[A-Z0-9(\"'\[])")
LLM_BUZZ_RE = re.compile(
    r"\b(?:delve[sd]?|delving|underscore[sd]?|underscoring|multifaceted|pivotal|intricate|"
    r"meticulous(?:ly)?|realm[s]?|tapestry|testament|unveil(?:s|ed|ing)?|showcas(?:e[sd]?|ing)|"
    r"nuanced|commendable|interplay|transformative|groundbreaking|paramount|"
    r"foster(?:s|ed|ing)?|harness(?:es|ed|ing)?|leverag(?:e[sd]?|ing))\b",
    re.I,
)
EAP_CONN_RE = re.compile(
    r"\b(?:moreover|furthermore|additionally|consequently|therefore|thus|hence|"
    r"however|nevertheless|nonetheless|subsequently|meanwhile|conversely|notably|importantly)\b",
    re.I,
)

# C1-C3 Hygiene Patterns
HTML_TAG_RE = re.compile(r"<[^>]+>")
LATEX_BLOCK_RE = re.compile(r"\$\$.*?\$\$|\\\[.*?\\\]|\\begin\{(?:equation|align|gather|math)\*?\}.*?\\end\{(?:equation|align|gather|math)\*?\}", re.S)
LATEX_INLINE_RE = re.compile(r"\$[^$\n]{1,120}\$|\\[a-zA-Z]+\{[^{}\n]{0,80}\}")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
TOC_DOTS_RE = re.compile(r"(?:\.\s*){5,}\d+")
VANCOUVER_CITE_RE = re.compile(r"\[\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\]")
HARVARD_CITE_RE = re.compile(
    r"\(\s*(?:e\.g\.?\s*,?\s*|see\s+|cf\.?\s*)?[A-Z][A-Za-z'’-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z'’-]+|\s+et\s+al\.?)?"
    r"\s*,\s*(?:19|20)\d{2}[a-z]?(?:\s*;\s*[A-Z][A-Za-z'’-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z'’-]+|\s+et\s+al\.?)?\s*,\s*(?:19|20)\d{2}[a-z]?)*\s*\)"
)
BOILERPLATE_LINE_RE = re.compile(
    r"^(?:all rights reserved|copyright\s*©|©\s*\d{4}|declaration of generative ai|"
    r"no generative ai tools were used|acknowledg(?:e)?ments?$|table of contents$|list of figures$|list of tables$)",
    re.I,
)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

DET_ART = {"a", "an", "the"}
DET_QUANT = {"each", "every", "all", "both", "some", "any", "no", "many", "several", "few", "most", "various"}
PRON_BARE = {"this", "these", "that", "those", "it", "its", "they", "them", "their"}
PRON_AUTH = {"we", "our", "ours", "us", "i", "my"}
PREP_OF = {"of"}
PREP_LOC = {"in", "on", "at", "within", "under", "over", "between", "among", "throughout", "across", "along"}
PREP_REL = {"for", "with", "by", "from", "to", "into", "through", "during", "after", "before", "without", "via", "upon"}
CONJ_ADD = {"and", "or", "nor", "plus"}
CONJ_BUT = {"but", "yet"}
CONJ_SUB = {"although", "though", "whereas", "while", "if", "unless", "because", "since", "when", "whenever", "whether", "once"}
REL_WH = {"which", "who", "whom", "whose", "where", "wherein", "whereby", "what", "how"}
EAP_CONN = {
    "moreover", "furthermore", "additionally", "consequently", "therefore", "thus", "hence",
    "however", "nevertheless", "nonetheless", "subsequently", "meanwhile", "conversely", "notably", "importantly",
}
AUX_BE = {"is", "are", "was", "were", "be", "been", "being"}
AUX_HAVE = {"has", "have", "had", "having"}
MODAL_SET = {"can", "could", "may", "might", "must", "shall", "should", "will", "would"}
NEG_COMP = {"not", "never", "neither", "none", "than", "as", "more", "less", "least", "higher", "lower", "greater", "smaller"}


def extract_clean_english_prose(raw_text: str, equalize_citations: bool = True) -> tuple[str, dict]:
    """Apply C1 (boilerplate/bilingual CJK filter), C2 (HTML/LaTeX scrub), and C3 (citation equalization)."""
    if not raw_text:
        return "", {"c1_stripped": 0, "c2_scrubbed": 0, "c3_citations_eq": 0}
    txt = html.unescape(raw_text)
    txt = re.sub(r"<br\s*/?>|</p>|</div>|</li>", "\n", txt, flags=re.I)
    c2_html = len(HTML_TAG_RE.findall(txt))
    txt = HTML_TAG_RE.sub(" ", txt)
    c2_math = len(LATEX_BLOCK_RE.findall(txt)) + len(LATEX_INLINE_RE.findall(txt)) + len(URL_RE.findall(txt))
    txt = LATEX_BLOCK_RE.sub(" ", txt)
    txt = LATEX_INLINE_RE.sub(" 0 ", txt)
    txt = URL_RE.sub(" ", txt)
    txt = TOC_DOTS_RE.sub(" ", txt)

    kept_paras = []
    c1_dropped = 0
    for para in re.split(r"[\r\n]+", txt):
        p = " ".join(para.split()).strip()
        if not p:
            continue
        if BOILERPLATE_LINE_RE.search(p):
            c1_dropped += 1
            continue
        # Handle bilingual abstracts where a Chinese paragraph precedes/follows the English abstract
        n_cjk = len(CJK_RE.findall(p))
        n_alpha = len(re.findall(r"[A-Za-z]", p))
        if n_cjk > 0 and n_cjk > 0.20 * max(n_alpha, 1):
            # Try to salvage contiguous English sentences inside mixed paragraph
            eng_sents = [
                s.strip() for s in re.split(r"[。！？\n]|(?<=[.?!])\s+", p)
                if len(re.findall(r"\b[A-Za-z]{2,}\b", s)) >= 6 and len(CJK_RE.findall(s)) <= 2
            ]
            if eng_sents:
                kept_paras.append(" ".join(eng_sents))
            else:
                c1_dropped += 1
            continue
        if len(re.findall(r"\b[A-Za-z]{2,}\b", p)) >= 4:
            kept_paras.append(p)

    joined = "\n\n".join(kept_paras)
    c3_cnt = 0
    if equalize_citations and joined:
        c3_cnt = len(HARVARD_CITE_RE.findall(joined)) + len(VANCOUVER_CITE_RE.findall(joined))
        joined = HARVARD_CITE_RE.sub("[1]", joined)
        joined = VANCOUVER_CITE_RE.sub("[1]", joined)
    return joined.strip(), {"c1_stripped": c1_dropped, "c2_scrubbed": c2_html + c2_math, "c3_citations_eq": c3_cnt}


def tok_id(tok: str, idx: int, prev_comma: bool) -> int:
    if tok == ",": return 1
    if tok == ";": return 2
    if tok == ":": return 3
    if tok in ("-", "–", "—"): return 4
    if tok == "(": return 5
    if tok == ")": return 6
    if tok == ".": return 7
    if tok in ("?", "!"): return 8
    if tok.startswith("[") or tok.startswith("("): return 27
    if tok[0].isdigit(): return 28 if ("%" in tok or "." in tok) else 29
    low = tok.lower()
    if low in DET_ART: return 9
    if low in DET_QUANT: return 10
    if low in PRON_BARE: return 11 if idx <= 1 else 12
    if low in PRON_AUTH: return 13
    if low in PREP_OF: return 14
    if low in PREP_LOC: return 15
    if low in PREP_REL: return 16
    if low in CONJ_ADD: return 17
    if low in CONJ_BUT: return 18
    if low in CONJ_SUB: return 19
    if low in REL_WH: return 20
    if low in EAP_CONN: return 21 if idx <= 2 else 22
    if low in AUX_BE: return 23
    if low in AUX_HAVE: return 24
    if low in MODAL_SET: return 25
    if low in NEG_COMP: return 26
    n = len(low)
    if tok.isupper() and n >= 2: return 30
    if idx > 0 and tok[0].isupper(): return 31
    if low.endswith(("tion", "sion", "ment", "ity", "ness", "ance", "ence")): return 32 if n <= 8 else 33
    if low.endswith("ing") and n >= 5: return 34 if prev_comma else 35
    if low.endswith("ed") and n >= 4: return 36 if n <= 7 else 37
    if low.endswith("ly") and n >= 4: return 38 if idx <= 2 else 39
    if low.endswith(("al", "ic", "ive", "ous", "able", "ible", "ary", "ory")) and n >= 5: return 40 if n <= 8 else 41
    return 42 if n <= 3 else 43 if n <= 5 else 44 if n <= 7 else 45 if n <= 9 else 46 if n <= 12 else 47


def encode_v30_tensors(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    sents = rf.split_sentences(re.sub(r"\s+", " ", (text or "").strip()))
    if len(sents) < 4:
        s_alt = [x.strip() for x in SENT_SPLIT_RE.split(re.sub(r"\s+", " ", (text or "").strip())) if len(x.split()) >= 4]
        sents = s_alt if len(s_alt) >= 4 else sents
    if len(sents) < 4:
        return None
    if len(sents) > MAX_SENTS_FT:
        idxs = np.linspace(0, len(sents) - 1, MAX_SENTS_FT, dtype=int).tolist()
        sents = [sents[i] for i in idxs]

    sym = np.zeros((MAX_SENTS_FT, MAX_TOKS_FT), dtype=np.uint8)
    scal = np.zeros((MAX_SENTS_FT, 12), dtype=np.float32)
    msk = np.zeros(MAX_SENTS_FT, dtype=np.float32)

    for si, s in enumerate(sents[:MAX_SENTS_FT]):
        toks = TOKEN_RE.findall(s)
        if not toks:
            continue
        msk[si] = 1.0
        pc, pid = False, 0
        wl, nc, ns, nn_c, npa, nnu, nsu, nb, ne = 0, 0, 0, 0, 0, 0, 0, 0, 0
        for ti, tk in enumerate(toks[:MAX_TOKS_FT]):
            tid = tok_id(tk, ti, pc)
            sym[si, ti] = tid
            if tk[0].isalpha(): wl += 1
            if tid == 1: nc += 1
            elif tid in (2, 3, 4): ns += 1
            elif tid in (32, 33): nn_c += 1
            elif tid in (36, 37) and pid == 23: npa += 1
            elif tid in (27, 28, 29): nnu += 1
            elif tid in (19, 20): nsu += 1
            elif tid == 11: nb += 1
            elif tid in (21, 22): ne += 1
            pc, pid = (tid == 1), tid
        nw = max(wl, 1)
        scal[si] = [
            nw / 30.0, float(nw <= 16), float(20 <= nw <= 32), float(nw >= 40),
            nc / 4.0, ns / 2.0, nn_c / nw, npa / nw, nnu / 3.0, nsu / 3.0,
            float(nb > 0), float(ne > 0),
        ]
    return sym, scal, msk


class HoloCadenceV30Net(nn.Module):
    """Production `HoloCadence-1D v3.0 (HoloCadence-1D)` at W=48 Full-Text Horizon."""

    def __init__(self) -> None:
        super().__init__()
        self.sym_emb = nn.Embedding(VOCAB_SIZE, 16, padding_idx=0)
        self.intra_c3 = nn.Conv1d(16, 16, kernel_size=3, padding=1)
        self.intra_c5 = nn.Conv1d(16, 16, kernel_size=5, padding=2)
        self.intra_proj = nn.Linear(96, 24)

        self.tcn1 = nn.Conv1d(36, 48, kernel_size=3, dilation=1, padding=1)
        self.tcn2 = nn.Conv1d(48, 48, kernel_size=3, dilation=2, padding=2)
        self.tcn3 = nn.Conv1d(48, 48, kernel_size=3, dilation=4, padding=4)

        self.trunk = nn.Sequential(nn.Linear(144, 64), nn.GELU(), nn.Dropout(0.12))
        self.W_reg = nn.Linear(64, 24, bias=False)
        self.W_auth = nn.Linear(64, 24, bias=False)
        self.cls_head = nn.Linear(27, 3)

    def forward(self, sym: torch.Tensor, scal: torch.Tensor, msk: torch.Tensor):
        B, M, L = sym.shape
        fs = sym.long().reshape(B * M, L)
        tm = (fs > 0).float().unsqueeze(1)
        e = self.sym_emb(fs).transpose(1, 2) * tm
        c = torch.cat([F.gelu(self.intra_c3(e)), F.gelu(self.intra_c5(e))], dim=1) * tm

        open_p = c[:, :, :5].mean(dim=2)
        mean_p = c.sum(dim=2) / tm.sum(dim=2).clamp(min=1.0)
        lens = tm.squeeze(1).sum(dim=1).long().clamp(min=1)
        ig = torch.arange(L, device=sym.device).unsqueeze(0)
        tail_m = ((ig >= (lens.unsqueeze(1) - 6).clamp(min=0)) & (ig < lens.unsqueeze(1))).float().unsqueeze(1)
        tail_p = (c * tail_m).sum(dim=2) / tail_m.sum(dim=2).clamp(min=1.0)

        intra = F.gelu(self.intra_proj(torch.cat([open_p, mean_p, tail_p], dim=1))).reshape(B, M, 24)
        H = torch.cat([intra, scal], dim=2) * msk.unsqueeze(2)
        me = msk.unsqueeze(1)
        x = H.transpose(1, 2)
        u1 = F.gelu(self.tcn1(x)) * me
        u2 = (F.gelu(self.tcn2(u1)) + u1) * me
        u = (F.gelu(self.tcn3(u2)) + u2) * me

        den = me.sum(dim=2).clamp(min=1.0)
        um = u.sum(dim=2) / den
        us = torch.sqrt(((u - um.unsqueeze(2)) ** 2 * me).sum(dim=2) / den + 1e-5)

        uc = (u[:, :16, :] - um[:, :16].unsqueeze(2)) * me
        fft_b = torch.log1p(torch.fft.rfft(uc, dim=2).abs()[:, :, 1:].mean(dim=2))

        k2 = torch.tensor([[[-1.0, -1.0, 1.0, 1.0]]], device=u.device).repeat(8, 1, 1) / 2.0
        k4 = torch.tensor([[[-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]]], device=u.device).repeat(8, 1, 1) / 4.0
        h2 = F.conv1d(u[:, :8, :], k2, padding=1, groups=8).abs()
        h2 = (h2 * me[:, :, : h2.shape[2]]).max(dim=2).values
        h4 = F.conv1d(u[:, 8:16, :], k4, padding=3, groups=8).abs()
        h4 = (h4 * me[:, :, : h4.shape[2]]).max(dim=2).values

        adj = (u[:, :16, :-1] * u[:, :16, 1:] * (me[:, :, :-1] * me[:, :, 1:])).sum(dim=2) / (den - 1.0).clamp(min=1.0)
        g = self.trunk(torch.cat([um, us, fft_b, h2, h4, adj], dim=1))
        rr, ra = self.W_reg(g), self.W_auth(g)
        zr, za = F.normalize(rr, dim=-1), F.normalize(ra, dim=-1)

        mid = M // 2
        hf = torch.norm(u[:, :, :mid].mean(dim=2) - u[:, :, mid:].mean(dim=2), dim=1, keepdim=True) / math.sqrt(48.0)
        flux = torch.cat([h2.mean(dim=1, keepdim=True), h4.max(dim=1, keepdim=True).values, hf], dim=1)
        return self.cls_head(torch.cat([rr, flux], dim=1)), zr, za, flux


def conformal_upper_quantile(scores: list[float] | np.ndarray, alpha: float = 0.05) -> float:
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    m = len(arr)
    if m == 0:
        return 1.0
    k = min(max(1, int(math.ceil((m + 1) * (1.0 - alpha)))), m)
    return float(arr[k - 1])


class FourGenerationETDScorer:
    """Unified CPU scorer for `HoloCadence-1D v3.0`, `ProseShield v2.3`, `ProseShield v2.2`, and Commercial `AIGC查重`."""

    def __init__(self) -> None:
        torch.set_num_threads(4)
        self.det_v22 = Detector()
        v23_bundle = pickle.loads(V23_PKL_PATH.read_bytes())
        self.v23_clf = v23_bundle["model"]
        self.v23_cols = v23_bundle["feature_cols"]
        self.v23_bt = v23_bundle["baseline"]

        self.net_v30 = HoloCadenceV30Net()
        sd = torch.load(V30_PT_PATH, map_location="cpu", weights_only=True)
        self.net_v30.load_state_dict(sd)
        self.net_v30.eval()

    def score_text(
        self,
        raw_text: str,
        doc_id: str = "etd",
        section_role: str = "Abstract",
        harmonized_genre: str = "Empirical_Research",
        macro_discipline: str = "CompAI",
        v22_domain: str = "CompAI",
        has_methods_sec: bool = False,
        has_results_sec: bool = False,
        min_words: int = 50,
    ) -> dict | None:
        # 1. Raw-surface text (only HTML/CJK cleanup, NO citation equalization) for Commercial AIGC查重 simulation
        surf_text, _ = extract_clean_english_prose(raw_text, equalize_citations=False)
        # 2. C1-C3 Hygiene text (with citation equalization) for HoloCadence-1D v3.0 & ProseShield v2.2/v2.3
        clean_text, hygiene_stats = extract_clean_english_prose(raw_text, equalize_citations=True)

        words_clean = rf.WORD.findall(clean_text)
        n_words = len(words_clean)
        if n_words < min_words:
            return None

        paras = [p.strip() for p in clean_text.split("\n\n") if p.strip()]
        ms = Manuscript(doc_id, [Section(section_role, paras)])
        groups = ms.groups()
        rows = [r for _, g in groups for r in g]
        if len(rows) < 4:
            return None

        descriptions = [rf.describe(r.text) for r in rows]
        n_sents = len(rows)

        # Surface commercial AIGC查重 features (computed before C3 citation equalization, just like commercial detectors)
        surf_sents = rf.split_sentences(re.sub(r"\s+", " ", surf_text))
        surf_w = np.asarray([len(rf.WORD.findall(s)) for s in surf_sents], dtype=np.float64) if len(surf_sents) >= 4 else np.asarray([d.words for d in descriptions], dtype=np.float64)
        surf_words_total = max(int(surf_w.sum()), 1)
        surf_med20_32 = float(np.mean((surf_w >= 20) & (surf_w <= 32)))
        surf_cv = float(surf_w.std() / max(surf_w.mean(), 1e-6))
        surf_eap_1k = 1000.0 * len(EAP_CONN_RE.findall(surf_text)) / surf_words_total
        # Exact prompt Commercial AIGC查重 Gate:
        comm_aigc_flag = int(surf_med20_32 >= 0.50 and (surf_cv <= 0.36 or surf_eap_1k >= 2.2))

        # Paragraph/block-level commercial AIGC查重 share (8-sentence ~200-word blocks; >=20% & >=30% redlines)
        if len(surf_sents) >= 8:
            blk_flags = []
            for st in range(0, len(surf_sents) - 8 + 1, 2):
                bw = surf_w[st : st + 8]
                btxt = " ".join(surf_sents[st : st + 8])
                b_med = float(np.mean((bw >= 20) & (bw <= 32)))
                b_cv = float(bw.std() / max(bw.mean(), 1e-6))
                b_eap = 1000.0 * len(EAP_CONN_RE.findall(btxt)) / max(int(bw.sum()), 1)
                blk_flags.append(int(b_med >= 0.50 and (b_cv <= 0.36 or b_eap >= 2.2)))
            comm_block_rate = float(np.mean(blk_flags)) if blk_flags else float(comm_aigc_flag)
        else:
            comm_block_rate = float(comm_aigc_flag)

        # C1-C3 Cleaned 1D Rhythm Metrics
        w = np.asarray([d.words for d in descriptions], dtype=np.float64)
        sent_len_mean = float(w.mean())
        sent_len_sd = float(w.std())
        sent_len_cv = float(sent_len_sd / max(sent_len_mean, 1e-6))
        sent_len_iqr = float(np.subtract(*np.percentile(w, [75, 25])))
        short_le16_share = float(np.mean(w <= 16))
        ultra_short_le12_share = float(np.mean(w <= 12))
        medium_20_32_share = float(np.mean((w >= 20) & (w <= 32)))
        long_ge40_share = float(np.mean(w >= 40))
        # Defensive sentence chopping: consecutive short-sentence burst rate
        micro_staccato_burst = float(np.mean((w[:-1] <= 16) & (w[1:] <= 16))) if len(w) >= 2 else 0.0
        local_alt_index = float(np.mean(np.abs(np.diff(w)) / np.maximum(w[1:] + w[:-1], 1.0))) if len(w) >= 2 else 0.20

        eap_hits = len(EAP_CONN_RE.findall(clean_text))
        eap_per_1k = 1000.0 * eap_hits / max(n_words, 1)
        llm_hits = len(LLM_BUZZ_RE.findall(clean_text))
        llm_per_1k = 1000.0 * llm_hits / max(n_words, 1)

        p_metrics = paragraph_metrics(rows, descriptions)
        monotone_run3 = float(p_metrics["monotone_run3_rate"] or 0.0)
        dag_ground = float(p_metrics["paragraph_dag_sink_grounding"] if p_metrics["paragraph_dag_sink_grounding"] is not None else 0.65)
        hollow_end = float(p_metrics["hollow_ending_rate"] or 0.0)
        nominal_rate = float(100.0 * sum(d.nominal for d in descriptions) / max(w.sum(), 1.0))
        num_cluster_per_sent = float(np.mean([d.clusters for d in descriptions]))
        noun_chain_gt3_share = float(np.mean([d.chain > 3 for d in descriptions]))

        # --- ProseShield v2.2 ---
        try:
            feats_v22 = rf.extract(ms.schema(v22_domain))
            doc_v22 = self.det_v22.score(feats_v22)
        except Exception:
            feats_v22 = page_features(rows, v22_domain)
            doc_v22 = self.det_v22.score(feats_v22)

        v22_prob = float(doc_v22["routed_ai_prob"])
        v22_flag_5pct = int(doc_v22["risk_tier"] != "HUMAN_CONSISTENT")
        v22_flag_1pct = int(doc_v22["risk_tier"] == "HIGH_RISK_1PCT")

        # Sliding 16-sentence windows for v2.3 features
        if n_sents >= 16:
            w_iqrs, w_meds, w_probs = [], [], []
            starts = list(range(0, n_sents - 16 + 1, 4))
            if starts[-1] != n_sents - 16:
                starts.append(n_sents - 16)
            for st in starts[:24]:
                bw = w[st : st + 16]
                w_iqrs.append(float(np.subtract(*np.percentile(bw, [75, 25]))))
                w_meds.append(float(np.mean((bw >= 20) & (bw <= 32))))
                w_probs.append(float(self.det_v22.window_score(rows[st : st + 16], descriptions[st : st + 16], v22_domain)))
            fixed16_iqr_eff = float(np.median(w_iqrs))
            fixed16_med20_32_eff = float(np.mean(w_meds))
            fixed16_prob_mean = float(np.mean(w_probs))
            fixed16_prob_p90 = float(np.percentile(w_probs, 90))
        else:
            fixed16_iqr_eff = sent_len_iqr
            fixed16_med20_32_eff = medium_20_32_share
            fixed16_prob_mean = v22_prob
            fixed16_prob_p90 = v22_prob

        # --- ProseShield v2.3 ---
        lb = length_bin(n_sents) or "4-15"
        bt = self.v23_bt
        md, sd_b = (
            bt["doc_fine"].get(f"{harmonized_genre}__{macro_discipline}__{lb}")
            or bt["doc_mid"].get(f"{harmonized_genre}__{lb}")
            or bt["doc_coarse"].get(lb, (0.34, 0.15))
        )
        baseline_residual = (v22_prob - md) / max(sd_b, 1e-4)
        qrole_key = f"{section_role}_0"
        mw, sw = (
            bt["win_fine"].get(f"{harmonized_genre}__{macro_discipline}__{qrole_key}")
            or bt["win_mid"].get(f"{harmonized_genre}__{qrole_key}", (0.42, 0.16))
        )
        max_win_z = (fixed16_prob_p90 - mw) / max(sw, 1e-4)

        fmap = {
            "v23_backbone_prob": v22_prob,
            "v23_wild_prob": float(doc_v22["dual_scale_wild_prob"]),
            "v23_stack_prob": float(doc_v22["dual_scale_stack_prob"]),
            "sent_len_mean": sent_len_mean,
            "sent_len_cv": sent_len_cv,
            "sent_len_iqr": sent_len_iqr,
            "fixed16_iqr_eff": fixed16_iqr_eff,
            "fixed16_med20_32_eff": fixed16_med20_32_eff,
            "fixed16_prob_mean": fixed16_prob_mean,
            "fixed16_prob_p90": fixed16_prob_p90,
            "short_le16_share": short_le16_share,
            "medium_20_32_share": medium_20_32_share,
            "local_alt_index": local_alt_index,
            "monotone_run3_rate": monotone_run3,
            "dag_sink_grounding": dag_ground,
            "hollow_ending_rate": hollow_end,
            "nominal_rate": nominal_rate,
            "num_cluster_per_sent": num_cluster_per_sent,
            "noun_chain_gt3_share": noun_chain_gt3_share,
            "eap_per_1k": eap_per_1k,
            "has_methods_sec": 1.0 if has_methods_sec else 0.0,
            "has_results_sec": 1.0 if has_results_sec else 0.0,
            "baseline_expected_prob": md,
            "baseline_residual_prob": baseline_residual,
            "max_win_residual_z": max_win_z,
        }
        x23 = np.asarray([[float(fmap[c]) for c in self.v23_cols]], dtype=np.float32)
        v23_prob = float(self.v23_clf.predict_proba(x23)[0, 1])

        # --- Flagship HoloCadence-1D v3.0 ---
        enc30 = encode_v30_tensors(clean_text)
        if enc30 is None:
            return None
        sym, scal, msk = enc30
        with torch.no_grad():
            lg30, _, _, flux30 = self.net_v30(
                torch.from_numpy(sym[None]),
                torch.from_numpy(scal[None]),
                torch.from_numpy(msk[None]),
            )
            pr30 = F.softmax(lg30, dim=-1)[0].numpy()
            fl30 = flux30[0].numpy()

        v30_ai_prob = float(1.0 - pr30[0])
        v30_hybrid_prob = float(pr30[1] + 0.65 * pr30[2])
        v30_pure_llm_prob = float(pr30[2])
        v30_haar_flux = float(fl30.mean())

        return {
            "n_words": n_words,
            "n_sents": n_sents,
            "length_bin": lb,
            "hygiene": hygiene_stats,
            # Commercial AIGC查重 Simulator
            "comm_aigc_flag": comm_aigc_flag,
            "comm_aigc_block_rate": round(comm_block_rate, 4),
            "comm_aigc_redline_20pct": int(comm_block_rate >= 0.20),
            "comm_aigc_redline_30pct": int(comm_block_rate >= 0.30),
            "surf_med20_32_share": round(surf_med20_32, 4),
            "surf_sent_len_cv": round(surf_cv, 4),
            "surf_eap_per_1k": round(surf_eap_1k, 4),
            # ProseShield v2.2
            "v22_prob": round(v22_prob, 5),
            "v22_flag_5pct": v22_flag_5pct,
            "v22_flag_1pct": v22_flag_1pct,
            # ProseShield v2.3
            "v23_prob": round(v23_prob, 5),
            "v23_residual_z": round(float(baseline_residual), 4),
            # Flagship HoloCadence-1D v3.0
            "v30_ai_prob": round(v30_ai_prob, 5),
            "v30_hybrid_prob": round(v30_hybrid_prob, 5),
            "v30_pure_llm_prob": round(v30_pure_llm_prob, 5),
            "v30_haar_flux": round(v30_haar_flux, 5),
            "v30_haar_s2": round(float(fl30[0]), 5),
            "v30_haar_s4": round(float(fl30[1]), 5),
            "v30_half_flux": round(float(fl30[2]), 5),
            # 1D Rhythm & Lexical Metrics
            "sent_len_mean": round(sent_len_mean, 3),
            "sent_len_cv": round(sent_len_cv, 4),
            "sent_len_iqr": round(sent_len_iqr, 3),
            "fixed16_iqr_eff": round(fixed16_iqr_eff, 3),
            "medium_20_32_share": round(medium_20_32_share, 4),
            "short_le16_share": round(short_le16_share, 4),
            "ultra_short_le12_share": round(ultra_short_le12_share, 4),
            "long_ge40_share": round(long_ge40_share, 4),
            "micro_staccato_burst": round(micro_staccato_burst, 4),
            "local_alt_index": round(local_alt_index, 4),
            "monotone_run3_rate": round(monotone_run3, 4),
            "hollow_ending_rate": round(hollow_end, 4),
            "dag_sink_grounding": round(dag_ground, 4),
            "eap_per_1k": round(eap_per_1k, 4),
            "llm_per_1k": round(llm_per_1k, 4),
            "llm_hits": int(llm_hits),
        }
