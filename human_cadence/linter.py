import math
import re
from prose_shield.documents import paragraphs, read_document
from prose_shield.rhythm_features import BUZZ, WORD, PARTICIPLE, describe, extract, split_sentences
from .corridors import FEATURES, distance, load_profile
from .planner import plan

HEADING_META_MODIFIERS = {
    "comprehensive", "unified", "universal", "holistic", "integrated", "systematic",
    "synergistic", "multifaceted", "multiscale", "multi-scale", "multimodal", "multi-modal",
    "multistage", "multi-stage", "end-to-end", "overarching", "novel", "robust",
    "framework", "paradigm", "landscape", "architecture", "roadmap", "blueprint",
    "unraveling", "unpacking", "elucidating", "deciphering", "leveraging", "harnessing",
}

SCAFFOLDING_PATTERNS = [
    r"\buniversal[\s\-]+(?:input|baseline|green|blue|sensing|3d)\w*",
    r"\bpure[\s\-]+(?:regional|inter[\s\-]*city)",
    r"\boffload\w*\b",
    r"\bstage[\s\-]*(?:[3-9]|\d{2,})\b",
    r"\bspec\s*\d+\b",
    r"\bexp[\s\-_]*\d+[a-z]?\b",
    r"\btrack[\s\-_]*\d+[a-z]?\b",
]

HYPOTHESIS_HEADER_PAT = re.compile(r"^\s*(?:hypothesis\s*\d*|h\d+)\s*[:.\-–—]", flags=re.I)
HINDSIGHT_LEAK_PATTERNS = [
    r"\b(?:double[sd]?|doubling|triple[sd]?|tripling|quadruple[sd]?|two[\s\-]*fold|three[\s\-]*fold|four[\s\-]*fold|halve[sd]?|most\s+potential|majority\s+of)\b",
    r"\d+(?:\.\d+)?\s*%",
    r"\b\d+\.\d+\b",
    r"(?:\d+\s*(?:--|–|-)\s*\d+|\b\d+)\s*(?:m|km|cm|mm|cny|usd|eur)\b",
    r"\bQ_?\{?\d+\}?\b",
]


def _audit_epistemic_order(doc):
    intro_nums, intro_words, res_nums, res_words = 0, 0, 0, 0
    hindsight_hits = []
    for role, p_idx, p in paragraphs(doc):
        words = len(WORD.findall(p))
        nums = len(re.findall(r"\b\d+(?:\.\d+)?%?", p))
        if role == "Introduction":
            intro_words += words
            intro_nums += nums
        elif role == "Results":
            res_words += words
            res_nums += nums
        if HYPOTHESIS_HEADER_PAT.search(p) or re.search(r"\bhypothesis\s+[1-9]\b", p, flags=re.I):
            stripped = re.sub(r"\b(?:Hypothesis\s*\d+|H_?\{?\d+\}?|[23]D)\b", "H", p, flags=re.I)
            leaks = [m.group(0) for pat in HINDSIGHT_LEAK_PATTERNS for m in re.finditer(pat, stripped, flags=re.I)]
            if leaks:
                hindsight_hits.append({"section": role, "paragraph": p_idx, "leaks": leaks[:8]})
    intro_rate = 100.0 * intro_nums / max(intro_words, 1)
    res_rate = 100.0 * res_nums / max(res_words, 1)
    return {
        "intro_numeric_per_100w": round(intro_rate, 4),
        "results_numeric_per_100w": round(res_rate, 4),
        "epistemic_specificity_gradient": round((res_rate + 0.1) / (intro_rate + 0.1), 4),
        "hypothesis_hindsight_leak_count": len(hindsight_hits),
        "hypothesis_hindsight_leaks": hindsight_hits,
    }


def _audit_boundaries(doc):
    headings = [str(sec.get("raw_title", "") or "").strip() for sec in doc.get("sections", []) if str(sec.get("raw_title", "") or "").strip()]
    h_toks = [w.lower() for h in headings for w in WORD.findall(h)]
    b_toks = [w.lower() for _, _, p in paragraphs(doc) for w in WORD.findall(p)]
    h_rate = 100.0 * sum(1 for w in h_toks if w in HEADING_META_MODIFIERS) / max(len(h_toks), 1)
    b_rate = 100.0 * sum(1 for w in b_toks if w in HEADING_META_MODIFIERS) / max(len(b_toks), 1)
    flagged_headings = []
    for idx, h in enumerate(headings, 1):
        h_flags = []
        low = h.lower()
        if any(w.lower() in HEADING_META_MODIFIERS for w in WORD.findall(low)):
            h_flags.append("heading_meta_modifier_spike")
        if ":" in h or " — " in h:
            h_flags.append("colon_slogan_heading")
        if any(re.search(pat, h, flags=re.I) for pat in SCAFFOLDING_PATTERNS):
            h_flags.append("dev_scaffolding_leak")
        if h_flags:
            flagged_headings.append({"sec_idx": idx, "heading": h, "flags": h_flags})
    return {
        "heading_meta_per_100w": round(h_rate, 4),
        "body_meta_per_100w": round(b_rate, 4),
        "boundary_to_body_meta_ratio": round((h_rate + 0.25) / (b_rate + 0.25), 4),
        "offending_headings": flagged_headings,
    }


def diagnose(path, discipline, calibration=None):
    ref = load_profile(discipline,calibration)
    doc = read_document(path,discipline)
    metrics = extract(doc).metrics
    flagged,plans = [],[]
    for role,i,p in paragraphs(doc):
        plans.append(dict(section=role,paragraph=i,**plan(p,ref)))
        run = []
        for j,s in enumerate(split_sentences(p)):
            info = describe(s)
            tags = []
            if role in ("Abstract","Introduction") and i==1 and j==0 and (info.words>20 or info.chain>3):
                tags.append("opening_overload")
            if info.chain>3:
                tags.append("noun_stack_gt3")
            if PARTICIPLE.search(s):
                tags.append("participial_ing_tail")
            if set(WORD.findall(s.lower())).intersection(BUZZ):
                tags.append("buzzword_hit")
            if any(re.search(pat, s, flags=re.I) for pat in SCAFFOLDING_PATTERNS):
                tags.append("dev_scaffolding_leak")
            if (HYPOTHESIS_HEADER_PAT.search(s) or re.search(r"\bhypothesis\s+[1-9]\b", s, flags=re.I)):
                s_clean = re.sub(r"\b(?:Hypothesis\s*\d+|H_?\{?\d+\}?|[23]D)\b", "H", s, flags=re.I)
                if any(re.search(pat, s_clean, flags=re.I) for pat in HINDSIGHT_LEAK_PATTERNS):
                    tags.append("hypothesis_hindsight_leak")
            if "table" in s.lower() and (info.clusters>=3 or metrics["main_tables_count"]>ref["corridors"]["main_tables_count"][1]):
                tags.append("table_overload")
            item = dict(section=role,paragraph=i,sentence=j+1,text=s,flags=tags)
            if 20<=info.words<=32:
                run.append(item)
                if len(run)==3:
                    for earlier in run[:2]:
                        earlier["flags"].append("monotone_mid_bloat_run")
                if len(run)>=3:
                    tags.append("monotone_mid_bloat_run")
            else:
                run = []
            flagged.append(item)
    pillars = dict(opening="intro_funnel_slope",cadence="sent_len_iqr",noun_restraint="mean_max_noun_chain",
                  register="ai_excess_buzz_per_1k",document_structure="main_tables_count")
    return dict(source=ref["source"],distance_mahalanobis=distance(metrics,ref),corridors=ref["corridors"],
                pillars={k:metrics[v] if math.isfinite(metrics[v]) else None for k,v in pillars.items()},
                boundary_diagnostics=_audit_boundaries(doc),
                epistemic_order_diagnostics=_audit_epistemic_order(doc),
                offending_sentences=[r for r in flagged if r["flags"]],paragraph_plans=plans)
