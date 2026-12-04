"""Deterministic English scientific-prose features. No fitted corpus parameters."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import re

import numpy as np


BUZZ = tuple("""delve delves delving delved underscore underscores underscoring
underscored showcase showcases showcasing showcased pivotal multifaceted intricate
meticulous meticulously commendable realm tapestry foster fostering fosters harness
harnessing leverage leveraging nuanced paramount testament interplay crucial
comprehensive groundbreaking notably""".split())
BUZZ_COLUMNS = [f"buzz_{w}_per_1k" for w in BUZZ]
HARD = re.compile(r"(?:delv\w*|underscor\w*|showcas\w*|meticulous\w*|pivotal|intricate|tapestry|realm|commendable|testament|multifaceted)$")
ROLES = ("Abstract", "Introduction", "Methods", "Results", "Discussion", "Conclusion", "Other")
NARRATIVE = ("Abstract", "Introduction", "Results", "Discussion", "Conclusion")
# Keep CO2, H2O, 3D and decimals intact. Punctuation outside numbers splits tokens.
WORD_PATTERN = r"(?:[^\W\d_]|\d+(?:[.,]\d+)*)+"
WORD = re.compile(WORD_PATTERN)
TOKEN = re.compile(WORD_PATTERN + r"|[^\s]")
PROTECTED = re.compile(
    r"(?i:\b(?:et\s+al|figs?|eqs?|sec|vs|cf|ca|approx|spp?|var|al|dr|prof|no)\."
    r"|\b(?:i\.e\.|e\.g\.))|\b[A-Z]\.|(?<=\d)\.(?=\d)"
)
END = re.compile(r"""[.!?]+(?:["'”’\)\]]+)?(?=\s|$)""")
ADDITIVE = re.compile(r"^(?:moreover|furthermore|additionally|importantly|notably|interestingly)\s*,", re.I)
CONTRAST = re.compile(r"^(?:however|conversely|nevertheless|nonetheless|yet|by contrast|in contrast|admittedly|even so)\s*,", re.I)
PARTICIPLE = re.compile(r"(?:^|[,;:—–])\s*[\"'“‘(]*\b[a-z]+ing\b", re.I)
NOMINAL = re.compile(r"(?:tion|sion|ment|ness|ity|ance|ence)$")
NUMBER = re.compile(r"(?<!\d)[+−-]?\d+(?:[.,]\d+)*(?:[eE][+−-]?\d+)?(?:\s*[%‰])?")
CLOSED = frozenset("""
a an the this that these those some any each every either neither all both enough few fewer
fewest many more most much several such another other others little less least same own no
none one ones two three first second last next following i me my mine myself we us our ours
ourselves you your yours yourself yourselves he him his himself she her hers herself it its
itself they them their theirs themselves oneself who whom whose which what whoever whomever
whatever whichever somebody someone something anybody anyone anything everybody everyone
everything nobody nothing somewhere elsewhere anywhere everywhere here there where wherever
when whenever why how however hence thus then than so too very almost already also always
ever never often sometimes usually rarely still even only just quite rather nearly merely
not nor and or but yet for if whether because since although though unless until while whilst
whereas once as lest provided providing despite albeit moreover furthermore additionally
nevertheless nonetheless conversely therefore otherwise indeed instead accordingly perhaps
about above across after against along alongside amid amidst among amongst around at before
behind below beneath beside besides between beyond by concerning considering depending
down during except excepting excluding from in including inside into like minus near of off
on onto opposite out outside over past per plus regarding round save through throughout
till to toward towards under underneath unlike up upon via versus vs with within without
according apart away back forth together namely respectively e g ie eg et al am is are was were
be been being have has had having do does did doing done can could may might must shall
should will would ought need dare cannot s t re ve d ll m
""".split())
VERBS = frozenset("""
show shows shown saw see sees seen find finds found indicate indicates suggest suggests
demonstrate demonstrates reveal reveals report reports present presents predict predicts
increase increases decrease decreases vary varies use uses remain remains provide provides
explain explains imply implies yield yields affect affects support supports include includes
require requires compare compares estimate estimates examine examines evaluate evaluates
measure measures test tests observe observes analyze analyse assess lead leads led make
makes made take takes took taken give gives gave given become becomes became differ differs
rise rises rose fall falls fell hold holds held run runs ran get gets got contain contains
allow allows follow follows account accounts occur occurs link links reflect reflects
""".split())
# Scientific plural nouns that would otherwise be split by the coarse -es heuristic.
ES_NOUNS = frozenset("species series indices matrices variables values changes rates sites samples sources processes differences responses analyses classes tissues boundaries particles surfaces temperatures approaches".split())
CHANNELS = ("words_div25", "short_le16", "relative_step", "word_chars_div7",
            "noun_chain_div5", "nominal_participle_per_word", "clause_per20",
            "num_paren_per20", "acronyms_per20", "subordinate_marker_per20", "prep_chain_per20", "section_position")
DENSITY_CHANNELS = (0, 3, 4, 5, 6, 7, 8)
CURVES = ("sent_len_mean", "short_sent_le16_share", "mean_max_noun_chain", "density")
REGISTER = ("ai_excess_buzz_per_1k", "zero_cliche_flag", "additive_opener_share",
            "concessive_contrast_opener_share", "mattr_50", "long_word_fano")
SENT_METRICS = ("mean_max_noun_chain", "p90_max_noun_chain", "share_noun_chain_gt3",
                "nominalization_participle_rate", "clause_punct_per_sent",
                "num_paren_per_sent", "mean_word_chars", "parallel_overload_share",
                "short_sent_le16_share", "crisp_8_16_share", "mid_bloat_20_32_share",
                "sent_len_mean", "sent_len_sd", "sent_len_cv", "sent_len_iqr",
                "lag1_sent_autocorr", "local_alternation_index", "fft_high_freq_power_share")
SCALAR_FEATURES = ("sent_len_mean", "sent_len_sd", "sent_len_cv", "short_sent_le16_share",
                   "crisp_8_16_share", "mid_bloat_20_32_share", "lag1_sent_autocorr",
                   "local_alternation_index", "fft_high_freq_power_share", "mean_word_chars",
                   "mean_max_noun_chain", "share_noun_chain_gt3", "nominalization_participle_rate",
                   "clause_punct_per_sent", "num_paren_per_sent", "parallel_overload_share",
                   "intro_funnel_slope", "opening_overload_index", "subordinate_per_sent", "prep_per_sent")
OPENING = ("abs_s1_words", "abs_s1_max_noun_chain", "intro_s1_words", "intro_p1_mean_words",
           "intro_funnel_slope", "intro_early_vs_late_density_delta", "opening_overload_index",
           "narrative_density_quad_curv")
MACRO = ("share_intro", "share_methods", "share_results", "share_discussion_conclusion",
         "abs_words", "body_words", "methods_to_intro_density_ratio",
         "methods_to_narrative_density_ratio", "has_si", "si_mentions_per_1k_words",
         "si_intensity_per_1k_words", "main_tables_count", "main_figs_count")
CORE = REGISTER + SENT_METRICS + OPENING + MACRO
NAN = float("nan")


def split_sentences(paragraph):
    # Match boundaries on a same-length shadow and slice the original punctuation.
    shadow = PROTECTED.sub(lambda m: m[0].replace(".", "\u2024"), paragraph)
    start = 0
    sentences = []
    for end in END.finditer(shadow):
        sentence = paragraph[start:end.end()].strip()
        if len(WORD.findall(sentence)) >= 4:
            sentences.append(sentence)
        start = end.end()
    tail = paragraph[start:].strip()
    if len(WORD.findall(tail)) >= 4:
        sentences.append(tail)
    return sentences


def max_noun_chain_len(text):
    best = run = 0
    for token in TOKEN.findall(text.lower()):
        if (not any(ch.isalpha() for ch in token) or token in CLOSED or token in VERBS or
                token.endswith("ed") or (token.endswith("es") and token not in ES_NOUNS)):
            run = 0
        else:
            run += 1
            best = max(best, run)
    return best


@dataclass(frozen=True)
class Sentence:
    words: int
    chars: int
    chain: int
    nominal: int
    clause: int
    clusters: int
    acronyms: int
    subordinate: int
    prep: int
    overload: bool
    additive: bool
    contrast: bool


SUBORDINATE = frozenset("which that although though whereas because while whilst since unless whether if".split())
PREPOSITIONS = frozenset("of in for with by from across through between under within into over among".split())


def describe(text):
    words = WORD.findall(text)
    lower = [w.lower() for w in words]
    nominal = sum(bool(NOMINAL.search(w)) for w in lower if len(w) >= 7)
    # Count matched blocks, including a nested pair as a second parenthesis pair.
    depth = pairs = 0
    for ch in re.findall(r"[()]", text):
        if ch == "(":
            depth += 1
        elif depth:
            depth -= 1
            pairs += 1
    clusters = len(NUMBER.findall(text)) + pairs
    opening = text.lstrip("\"'‘“(")
    return Sentence(len(words), sum(map(len, words)), max_noun_chain_len(text),
                    nominal + len(PARTICIPLE.findall(text)), len(re.findall("[,;—–]", text)),
                    clusters, sum(w.isupper() and sum(ch.isalpha() for ch in w) >= 2 for w in words),
                    sum(w in SUBORDINATE for w in lower), sum(w in PREPOSITIONS for w in lower),
                    clusters >= 3 or (text.count(",") >= 3 and lower.count("and") + lower.count("or") >= 2),
                    bool(ADDITIVE.match(opening)), bool(CONTRAST.match(opening)))


def mattr(words):
    n = len(words)
    if not n:
        return NAN
    width = min(50, n)
    window = Counter(words[:width])
    total = len(window)
    for i in range(width, n):
        old = words[i - width]
        window[old] -= 1
        if not window[old]:
            del window[old]
        window[words[i]] += 1
        total += len(window)
    return total / (width * (n - width + 1))


def register(paragraph_words, sentences):
    words = [w for p in paragraph_words for w in p]
    counts = Counter(words)
    rate = 1000 / len(words) if words else NAN
    long_counts = [sum(len(w) >= 9 for w in p) for p in paragraph_words]
    long_mean = np.mean(long_counts) if long_counts else 0
    values = (sum(counts[w] for w in BUZZ) * rate, not any(HARD.fullmatch(w) for w in counts),
              np.mean([s.additive for s in sentences]) if sentences else NAN,
              np.mean([s.contrast for s in sentences]) if sentences else NAN, mattr(words),
              np.var(long_counts) / long_mean if long_mean else NAN)
    return dict(zip(REGISTER, values)), {c: counts[w] * rate for w, c in zip(BUZZ, BUZZ_COLUMNS)}


def sentence_metrics(sentences):
    if not sentences:
        return dict.fromkeys(SENT_METRICS, NAN)
    w = np.array([s.words for s in sentences], dtype=float)
    c = np.array([s.chain for s in sentences])
    power = np.abs(np.fft.rfft(w - w.mean())) ** 2
    # Combine positive and negative frequency energy, excluding the unpaired Nyquist bin.
    stop = -1 if len(w) % 2 == 0 else None
    power[1:stop] *= 2
    freq = np.fft.rfftfreq(len(w))
    autocorr = NAN
    if len(w) >= 3 and np.ptp(w[:-1]) and np.ptp(w[1:]):
        autocorr = np.corrcoef(w[:-1], w[1:])[0, 1]
    values = (c.mean(), np.percentile(c, 90), np.mean(c > 3),
              100 * sum(s.nominal for s in sentences) / w.sum(),
              np.mean([s.clause for s in sentences]), np.mean([s.clusters for s in sentences]),
              sum(s.chars for s in sentences) / w.sum(), np.mean([s.overload for s in sentences]),
              np.mean(w <= 16), np.mean((8 <= w) & (w <= 16)), np.mean((20 <= w) & (w <= 32)),
              w.mean(), w.std(), w.std() / w.mean(), np.subtract(*np.percentile(w, [75, 25])),
              autocorr, np.mean(np.abs(np.diff(w)) / (w[1:] + w[:-1])) if len(w) > 1 else NAN,
              power[freq >= .25].sum() / power[1:].sum() if power[1:].sum() else NAN)
    return dict(zip(SENT_METRICS, values))


def channels(sentences, positions):
    x = np.array([(s.words / 25, s.words <= 16, 0, s.chars / (7 * s.words), s.chain / 5,
                   s.nominal / s.words, 20 * s.clause / s.words, 20 * s.clusters / s.words,
                   20 * s.acronyms / s.words, 20 * s.subordinate / s.words,
                   20 * s.prep / s.words, p) for s, p in zip(sentences, positions)],
                 dtype=float).reshape(-1, 12)
    w = np.array([s.words for s in sentences])
    x[1:, 2] = np.diff(w) / (w[1:] + w[:-1] + 1)
    return x


def interpolate(values, size):
    u = np.linspace(0, 1, len(values))
    grid = np.linspace(0, 1, size)
    return np.stack([np.interp(grid, u, col) for col in values.T])


@dataclass
class PaperFeatures:
    metrics: dict
    seq: np.ndarray
    mask: np.ndarray
    uniform: np.ndarray
    seed_doc: dict | None = None



def extract(paper):
    ordered = sorted(paper["sections"], key=lambda s: s["sec_idx"])
    sections = [("Abstract", paper["abstract_paragraphs"])]
    sections.extend((s["canonical_role"], s["paragraphs"]) for s in ordered)
    by_role = defaultdict(list)
    tokens = defaultdict(list)
    document_paragraphs = []
    positions = defaultdict(list)
    intro_p1 = []
    metrics = {k: paper[k] for k in ("paper_id", "doi", "pmcid", "source_api", "discipline",
                                      "tier", "journal_code", "era", "pub_year", "pub_date")}
    for role, paragraphs in sections:
        block = []
        for paragraph in paragraphs:
            words = WORD.findall(paragraph.lower())
            current = [describe(s) for s in split_sentences(paragraph)]
            if role == "Introduction" and not tokens[role]:
                intro_p1 = current
            tokens[role].append(words)
            document_paragraphs.append(words)
            block.extend(current)
        by_role[role].extend(block)
        positions[role].extend(np.linspace(0, 1, len(block)))
    for role in ROLES:
        local, _ = register(tokens[role], by_role[role])
        local.update(sentence_metrics(by_role[role]))
        metrics.update({f"{role.lower()}_{k}": v for k, v in local.items()})
    narrative = [s for r in NARRATIVE for s in by_role[r]]
    if not narrative:
        raise ValueError(f"{paper['paper_id']}: no eligible narrative sentences")
    x = channels(narrative, [p for r in NARRATIVE for p in positions[r]])
    # Fixed dimensionless components; within-paper z scores never see another paper.
    component = x[:, DENSITY_CHANNELS]
    sd = component.std(axis=0)
    z = np.divide(component - component.mean(axis=0), sd,
                  out=np.zeros_like(component), where=sd > 1e-12).mean(axis=1)
    sizes = {r: sum(map(len, tokens[r])) for r in ROLES}
    doc_register, buzz = register(document_paragraphs, narrative)
    metrics.update(doc_register)
    metrics.update(buzz)
    metrics.update(sentence_metrics(narrative))
    metrics.update(subordinate_per_sent=np.mean([s.subordinate for s in narrative]),
                   prep_per_sent=np.mean([s.prep for s in narrative]))
    abstract, intro = by_role["Abstract"], by_role["Introduction"]
    a, n = len(abstract), len(intro)
    zi = z[a:a+n]
    third = (n + 2) // 3
    opening = [*z[:min(1, a)], *zi[:2]]
    vals = (abstract[0].words if a else NAN, abstract[0].chain if a else NAN,
            intro[0].words if n else NAN, np.mean([s.words for s in intro_p1]) if intro_p1 else NAN,
            np.polyfit(np.linspace(0, 1, n), zi, 1)[0] if n >= 2 else NAN,
            zi[-third:].mean() - zi[:third].mean() if n >= 2 else NAN,
            np.mean(opening) if opening else NAN,
            np.polyfit(np.linspace(0, 1, len(x)), z, 2)[0] if len(x) >= 3 else NAN)
    metrics.update(zip(OPENING, vals))
    body = sum(sizes.values()) - sizes["Abstract"]
    shares = [v / body if body else NAN for v in (sizes["Introduction"], sizes["Methods"],
              sizes["Results"], sizes["Discussion"] + sizes["Conclusion"])]
    methods = channels(by_role["Methods"], positions["Methods"])
    md = methods[:, DENSITY_CHANNELS].mean() if len(methods) else NAN
    meta = paper["meta_counts"]
    mentions = meta["n_si_text_mentions"]
    total = sum(sizes.values())
    vals = (*shares, sizes["Abstract"], body, md / component[a:a+n].mean() if n else NAN,
            md / component.mean(), bool(mentions or meta["n_si_elements"]), 1000 * mentions / total,
            1000 * (mentions + meta["n_si_elements"]) / total, meta["n_main_tables"], meta["n_main_figs"])
    metrics.update(zip(MACRO, vals))
    metrics["n_narrative_sentences"] = len(x)
    seq = np.zeros((12, 160), np.float32)
    used = min(160, len(x))
    seq[:, :used] = x[:used].T
    mask = np.arange(160) < used
    return PaperFeatures(metrics, seq, mask, interpolate(x, 128).astype(np.float32))
