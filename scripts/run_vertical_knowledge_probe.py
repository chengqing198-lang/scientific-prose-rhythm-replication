"""Reproduce the fixed-input, source-disjoint CPU probe. Run with the specified python -B."""
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
RAW = ROOT.parents[1] / "paper7_scientific_prose_rhythm/phase1_scaleup/11_pretraining_structural_collapse_pilot/work/streamed_raw_cohorts_v2.parquet"
RAID = ROOT / "data_cache/raid_knowledge_slice.parquet"
OP = ROOT.parent / "scripts/m10_cpu_operators.py"
LINE = ROOT.parents[1] / "paper8_sciedit_rlvr"
CLI = Path.home() / ".gemini/config/skills/academic-prose-deai/scripts/wmbe_and_gate0_cli.py"
os.environ["M10_LINE8_ROOT"] = str(LINE)
os.environ["M10_WMBE_CLI"] = str(CLI)
sys.path.insert(0, str(OP.parent))
import m10_cpu_operators as op
from wmbe import classical_baselines as classical

SEEDS = (0, 1, 2)
SHARDS = 6
PAIR = {"C1": "K1", "A1": "K1", "C2": "K2", "A5": "K2", "C3": "K3", "A4": "K3"}
FEATURES = list(dict.fromkeys(op.CLASSICAL + op.ADAPTIVE + op.FULL))
VIEWS = ("raw", "masked", "glyph")
SOURCES = [RAW, RAID, OP, CLI, Path(op.V1.__file__), Path(classical.__file__),
           Path(op.ENCODER.__file__), Path(op.ENCODER.__file__).with_name("vocab.json"),
           *sorted((CLI.parent / "assets").glob("*"))]
GLYPHS = dict(zip("aeocp", "аеоср"))
LEX = "Lexical_BoW_CPU"
SURF = "Classical_Surface"
FAST = "M10_FastCPU"
ADAPT = "M10_LengthAdaptive"
DUAL = "M10_DualScaleWMBE"
HYB = "Hybrid_BoW_plus_M10"
MODELS = [SURF, LEX, FAST, ADAPT, DUAL, HYB]


def digest(s):
    return hashlib.sha256(s).hexdigest()


def hashes():
    return {str(p): digest(p.read_bytes()) for p in SOURCES}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def load_frame():
    k = pd.read_parquet(RAW, columns=["cohort", "text", "idx"])
    k["pair"] = k.cohort.str.split("_").str[0].map(PAIR)
    k = k[k.pair.notna()].copy()
    k["ai"] = k.cohort.str.startswith("C").astype(int)
    k["domain"] = "knowledge"
    k["source_id"] = k.text.map(lambda t: "knowledge/" + fingerprint(t))
    k["id"] = k.cohort + "/" + k.idx.astype(str)
    r = pd.read_parquet(RAID).rename(columns={"generation": "text"})
    r["ai"] = r.model.ne("human").astype(int)
    assert len(k) == 6900 and len(r) == 5190
    assert r[["text","attack","domain","source_id","model"]].notna().all().all()
    f = pd.concat([k, r], ignore_index=True)
    assert f.id.is_unique and f.text.str.strip().ne("").all()
    f["words"] = f.text.str.split().str.len()
    return f


def fingerprint(t):
    return digest(" ".join(t.casefold().split()).encode())


def mask_text(t):
    t = re.sub(r"(?:https?://|www\.)[^\s<>]+", " ", t, flags=re.I)
    t = re.sub(r"[#*"+chr(96)+r"]+", "", t)
    # Remove command markup but retain the prose inside its argument.
    t = re.sub(r"\\[a-zA-Z]+\*?", "", t).translate(str.maketrans({"{":" ", "}":" "}))
    parts = []
    for para in re.split(r"\n\s*\n", t):
        sentences = []
        for sent in classical.sentences(para):
            first = re.search(r"[^\W_]", sent)
            def replace(m):
                token = m.group()
                if token[0].isdigit():
                    return "NUM"
                return "ENT" if token != "I" and m.start() != first.start() else token
            sentences.append(re.sub(r"\d+|\b[A-Z][^\W\d_]*", replace, sent))
        parts.append(" ".join(sentences))
    return "\n\n".join(parts)


def glyph_text(t):
    rng = np.random.default_rng(int(digest(t.encode())[:16], 16))
    positions = [m.start() for m in re.finditer("[aeocp]", t)]
    n = min(len(positions), round(.15 * len(t)))
    out = list(t)
    for pos in rng.choice(positions, n, replace=False):
        out[pos] = GLYPHS[out[pos]]
    return "".join(out), n


def shard_job(shard):
    frame = load_frame()
    vectorizer = HashingVectorizer(ngram_range=(1, 2), n_features=2**16, dtype=np.float64)
    for view in VIEWS:
        ids = np.arange(len(frame) if view == "raw" else 6900)
        ids = np.array_split(ids, SHARDS)[shard]
        texts = frame.text.iloc[ids].tolist()
        changes = 0
        chars = sum(map(len, texts))
        if view == "masked":
            texts = list(map(mask_text, texts))
        if view == "glyph":
            transformed = [glyph_text(t) for t in texts]
            texts = [t for t, _ in transformed]
            changes = sum(n for _, n in transformed)
        values = np.array([[v[k] for k in FEATURES] for v in map(op.extract_all, texts)])
        bow = vectorizer.transform(texts)
        assert np.isfinite(values).all() and np.isfinite(bow.data).all()
        pref = WORK / f"feature_{view}_{shard}"
        sparse.save_npz(str(pref) + "_bow.npz", bow, compressed=False)
        np.savez(str(pref) + ".npz", dense=values, ids=ids, chars=chars, changes=changes,
                 fingerprints=np.array(list(map(fingerprint, texts)), dtype="U64"))
        print(f"extracted {view} shard {shard} ({len(ids)} rows)", flush=True)


def prepare():
    before = hashes()
    dump(WORK / "vertical_input_hashes.json", before)
    def run_shard(i):
        subprocess.run([sys.executable, "-B", __file__, "--shard", str(i)], check=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run_shard, range(SHARDS)))
    assert before == hashes()
    dump(WORK / "vertical_features_receipt.json", {
        "inputs": before, "features": FEATURES, "feature_code_sha256": feature_code_hash(),
        "files": {p.name: digest(p.read_bytes()) for p in sorted(WORK.glob("feature_*.npz"))}})


def feature_code_hash():
    return digest(Path(__file__).read_bytes().split(b"# END FEATURE CODE")[0])


# END FEATURE CODE

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
import warnings

warnings.simplefilter("error", ConvergenceWarning)
sys.path.insert(0, str(ROOT.parents[1] / "research_guardrails_cli"))
from research_guardrails.leakage import audit_split

GRID = (.1, 1., 10.)
COLS = {k: [FEATURES.index(s) for s in v] for k, v in
        [(SURF, op.CLASSICAL), (FAST, op.FAST), (ADAPT, op.ADAPTIVE), (DUAL, op.FULL)]}
ATTACKS = ["none", "paraphrase", "synonym", "homoglyph", "alternative_spelling",
           "whitespace", "article_deletion"]
FAMILIES = ["gpt4", "chatgpt", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat", "gpt3"]
DOMAINS = ["abstracts", "news"]
LENGTHS = ["all", "<150", "150-299", ">=300"]


def bytes_hash(a):
    return digest(np.ascontiguousarray(a).tobytes())


def read_features():
    receipt = json.loads((WORK / "vertical_features_receipt.json").read_text(encoding="utf-8"))
    assert hashes() == receipt["inputs"] and receipt["feature_code_sha256"] == feature_code_hash()
    assert len(receipt["files"]) == SHARDS * len(VIEWS) * 2
    for name, expected in receipt["files"].items():
        assert digest((WORK / name).read_bytes()) == expected
    banks, changes, chars = {}, 0, 0
    for view in VIEWS:
        mats, dense, fp, ids = [], [], [], []
        for i in range(SHARDS):
            prefix = str(WORK / f"feature_{view}_{i}")
            mats.append(sparse.load_npz(prefix + "_bow.npz"))
            with np.load(prefix + ".npz", allow_pickle=False) as a:
                dense.append(a["dense"])
                fp.extend(a["fingerprints"])
                ids.extend(a["ids"])
                if view == "glyph":
                    changes += int(a["changes"])
                    chars += int(a["chars"])
        assert np.array_equal(ids, np.arange(12090 if view == "raw" else 6900))
        x, d = sparse.vstack(mats, format="csr"), np.vstack(dense)
        assert np.isfinite(x.data).all() and np.isfinite(d).all()
        banks[view] = (x, d, np.array(fp))
    return banks, {"substitutions":changes, "original_characters":chars, "fraction":changes/chars}


def identity_groups(f, banks, view):
    # Connected components tie rows with shared source, normalized text, or RAID title.
    n = len(f)
    parent = list(range(n))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first = {}
    for i, row in enumerate(f.itertuples()):
        keys = [("source",row.source_id), ("text",banks["raw"][2][i])]
        if view != "raw" and i < 6900:
            keys.append(("masked",banks[view][2][i]))
        if pd.notna(row.title) and row.title.strip():
            keys.append(("title", " ".join(row.title.casefold().split())))
        for key in keys:
            parent[root(i)] = root(first.setdefault(key, i))
    return np.array([root(i) for i in range(n)])


def split(ids, target, groups, seed, n):
    if min(len(set(groups[ids[target[ids]==k]])) for k in (0,1)) < 2:
        raise ValueError("one independent source group for a training class")
    for trial in range(12):
        folds = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed+trial)
        for a, b in folds.split(ids, target[ids], groups[ids]):
            a, b = ids[a], ids[b]
            if len(np.unique(target[a])) == len(np.unique(target[b])) == 2:
                assert set(groups[a]).isdisjoint(groups[b])
                return a, b
    raise ValueError("insufficient two-class source groups for grouped validation")


def fit_model(x, y, c, seed):
    is_bow = sparse.issparse(x)
    scaler = None if is_bow else StandardScaler().fit(x)
    xfit = x if scaler is None else scaler.transform(x)
    model = LogisticRegression(C=c, solver="liblinear" if is_bow else "lbfgs",
                               dual=is_bow, tol=1e-5, max_iter=1500, random_state=seed)
    model.fit(xfit, y)
    return scaler, model


def logits(model, x):
    scaler, lr = model
    p = lr.decision_function(x if scaler is None else scaler.transform(x))
    assert np.isfinite(p).all()
    return p


def model_state(model):
    s, lr = model
    result = {"C":lr.C, "coef":bytes_hash(lr.coef_), "intercept":bytes_hash(lr.intercept_)}
    if s is not None:
        result.update(mean=bytes_hash(s.mean_), scale=bytes_hash(s.scale_))
    return result


def choose(x, y, groups, ids, seed):
    if min(len(set(groups[ids[y[ids]==k]])) for k in (0,1)) < 2:
        return 1., {"C":1., "reason":"single minority source in training; fixed C"}
    tr, val = split(ids, y, groups, seed, 3)
    return choose_xy(x[tr], y[tr], x[val], y[val], seed, tr, val)


def choose_xy(xtr, ytr, xval, yval, seed, tr, val):
    aucs = [float(roc_auc_score(yval, logits(fit_model(xtr, ytr, c, seed), xval))) for c in GRID]
    return GRID[int(np.argmax(aucs))], {"fit_rows":bytes_hash(tr), "validation_rows":bytes_hash(val),
                                         "auc":aucs, "C":GRID[int(np.argmax(aucs))]}


def fit_suite(bank, train, y, groups, seed):
    # Only training labels are accepted here. All fold indices below are train-local.
    bow = bank[0][train]
    dense = bank[1][train]
    ids = np.arange(len(y))
    state, models = {}, {}
    for name, cols in COLS.items():
        feat = dense[:,cols]
        c, evidence = choose(feat, y, groups, ids, seed)
        models[name] = fit_model(feat, y, c, seed)
        state[name] = {"selection":evidence, "final":model_state(models[name])}
    selection = []
    def lexical_fit(it):
        c, evidence = choose(bow, y, groups, it, seed)
        m = fit_model(bow[it], y[it], c, seed)
        selection.append({"selection":evidence, "fit":model_state(m), "rows":bytes_hash(it)})
        return m
    models[LEX] = lexical_fit(ids)
    state[LEX] = {"final":model_state(models[LEX]), "selection":selection[0]["selection"]}

    def oof(it):
        # Re-select the lexical C without each OOF block, then predict that block.
        a, b = split(it, y, groups, seed, 2)
        out = np.empty(len(ids))
        for tr, va in ((a,b), (b,a)):
            out[va] = logits(lexical_fit(tr), bow[va])
        return np.column_stack((out[it], dense[it][:,COLS[ADAPT]]))

    # The meta validation groups never enter the meta-training OOF fits or selectors.
    tr, va = split(ids, y, groups, seed, 3)
    meta_tr = oof(tr)
    val_lex = logits(lexical_fit(tr), bow[va])
    meta_val = np.column_stack((val_lex, dense[va][:,COLS[ADAPT]]))
    c, evidence = choose_xy(meta_tr, y[tr], meta_val, y[va], seed, tr, va)
    meta = oof(ids)
    models[HYB] = fit_model(meta, y, c, seed)
    state[HYB] = {"selection":evidence, "lexical_fits":selection[1:],
                  "full_oof_sha256":bytes_hash(meta[:,0]), "final":model_state(models[HYB])}
    return models, state


def predict(models, bank, te):
    d = bank[1][te]
    p = {name:logits(models[name], d[:,cols]) for name, cols in COLS.items()}
    p[LEX] = logits(models[LEX], bank[0][te])
    p[HYB] = logits(models[HYB], np.column_stack((p[LEX], d[:,COLS[ADAPT]])))
    return p


def group_halves(f, seed):
    # Exact 50/50 (floor/ceil for odd N) within domain. Preserve a separate
    # 50/50 split of human clean sources; AI-only sources also receive sides.
    sides = {}
    rng = np.random.default_rng(seed)
    for dom in DOMAINS:
        d = f[f.domain.eq(dom)]
        human = set(d.loc[d.attack.eq("none") & d.ai.eq(0), "source_id"])
        others = set(d.source_id) - human
        for pool in [human, others]:
            order = rng.permutation(sorted(pool))
            for i, g in enumerate(order):
                sides[g] = int(i >= len(order)//2)
    return f.source_id.map(sides).fillna(-1).to_numpy(int)


def run_fit(f, banks, groups, train, tests, train_view, labels, seed):
    test = np.unique(np.concatenate([i for _,i in tests]))
    train = train[~np.isin(groups[train], groups[test])]
    assert set(groups[train]).isdisjoint(groups[test])
    assert set(f.source_id.iloc[train]).isdisjoint(f.source_id.iloc[test])
    for view, rows in tests:
        assert set(banks[train_view][2][train]).isdisjoint(banks[view][2][rows])
    evidence = audit_split(pd.DataFrame({"group":f.source_id.iloc[np.r_[train,test]].to_numpy(),
                             "split":["train"]*len(train) + ["test"]*len(test)}), group_col="group")
    assert evidence["passed"]
    y = labels[train]
    state = {"train_rows":bytes_hash(train), "test_rows":bytes_hash(test), "n_train":len(train),
             "n_train_ai":int(y.sum()), "n_train_human":int(len(y)-y.sum()),
             "source_overlap":0,"train_sources":f.source_id.iloc[train].nunique(),
             "test_sources":f.source_id.iloc[test].nunique()}
    for side, ids in [("train",train),("test",test)]:
        unique = sorted(set(f.source_id.iloc[ids]))
        state[side+"_source_sha256"] = digest("\n".join(unique).encode())
        state[side+"_generators"] = {str(k):int(v) for k,v in f.model.iloc[ids].value_counts().items()}
    if len(np.unique(y)) < 2:
        state["status"] = "one_class_training_set"
        return {}, state
    models, selections = fit_suite(banks[train_view], train, y, groups[train], seed)
    pred = {v:predict(models,banks[v],te) for v,te in tests}
    state.update(status="fitted", models=selections,
                 scores={v:{m:bytes_hash(a) for m,a in scores.items()} for v,scores in pred.items()},
                 decisions={v:{m:bytes_hash(a>=0) for m,a in scores.items()} for v,scores in pred.items()})
    return pred, state


def evaluate(seed, *, anchored=False, emit=True):
    f = load_frame()
    banks, attack_info = read_features()
    groups = {v:identity_groups(f,banks,v) for v in ("raw","masked")}
    y = f.ai.to_numpy()
    w = f.words.to_numpy()
    clean = f.attack.eq("none").to_numpy()
    knowledge = f.domain.eq("knowledge").to_numpy()
    side = group_halves(f, seed)
    rows, splits, normal, scrambled, refits = [], {}, {}, {}, {}
    idx = np.flatnonzero

    def fit(name, tr, tests, learn="raw", audit=True):
        normal_pred, state = run_fit(f,banks,groups[learn],tr,tests,learn,y,seed)
        splits[name] = {k:v for k,v in state.items() if k not in ("models","scores","decisions")}
        splits[name]["identity_exclusions"] = len(tr)-state["n_train"]
        if not audit:
            splits[name]["selection_and_fit"] = state["models"]
        if audit:
            te = np.unique(np.concatenate([i for _,i in tests]))
            new = y.copy()
            perm = np.random.default_rng(seed+416).permutation(y[te])
            new[te] = 1-y[te] if np.array_equal(perm,y[te]) else perm
            assert (new[te]!=y[te]).any() and np.array_equal(new[tr],y[tr])
            _, repeat = run_fit(f,banks,groups[learn],tr,tests,learn,new,seed)
            normal[name], scrambled[name] = state, repeat
            assert state == repeat, name
            refits[name] = {"changed_test_labels":int((new[te]!=y[te]).sum()),
                            "compared_model_scores":sum(len(i)*len(MODELS) for _,i in tests) if normal_pred else 0}
        if emit:
            print(f"seed {seed} {name} {state['status']}", flush=True)
        return normal_pred.get(learn, {}), normal_pred

    def measure(test, case, domain, condition, length, ids, score, mask=None):
        mask = np.ones(len(ids), bool) if mask is None else mask
        labels = y[ids[mask]]
        reason = (None if score else "one_class_training_set")
        if not len(labels):
            reason = "empty_test_cell"
        if reason is None and len(np.unique(labels)) != 2:
            reason = "one_class_test_cell"
        values = {m:None if reason else float(roc_auc_score(labels, score[m][mask])) for m in MODELS}
        row = dict(test=test,case=case,domain=domain,condition=condition,length=length,seed=seed,
                   n_ai=int(labels.sum()),n_human=int(len(labels)-labels.sum()),status=reason or "ok",auc=values)
        rows.append(row)
        return row

    if anchored:
        # Sensitivity check for the narrower interpretation in which every eligible
        # AI source must have a clean human document in this very slice.
        dom = "abstracts"
        eligible = clean & f.domain.eq(dom)
        eligible &= f.source_id.isin(f.source_id[eligible & f.ai.eq(0)])
        for family in FAMILIES:
            tr = idx(eligible & (side==0) & f.model.ne(family))
            te = idx(eligible & (side==1) & f.model.isin(["human",family]))
            score,_ = fit(f"V2b_human_sources/{dom}/{family}",tr,[("raw",te)])
            measure("V2b_human_sources",family,dom,"none","all",te,score)
        for name,data in [("rows",rows),("splits",splits),("normal",normal),
                          ("scrambled",scrambled),("refits",refits)]:
            dump(WORK / f"anchored_{seed}_{name}.json", data)
        return

    for pair in ("K1","K2","K3"):
        te = idx(f.pair.eq(pair))
        tr = idx(knowledge & ~f.pair.eq(pair))
        _, preds = fit("V1/"+pair+"/raw",tr,[("raw",te),("glyph",te),("masked",te)],audit=False)
        masked, _ = fit("V1/"+pair+"/masked",tr,[("masked",te)],learn="masked",audit=False)
        for cond, scores in [("Raw_OOD",preds["raw"]),("Homoglyph_15pct_Attack",preds["glyph"]),
                             ("DeFormatted_EntityMasked_OOD",masked)]:
            for length, mask in [("all",None),(">=250",w[te]>=250)]:
                measure("V1",pair,"knowledge",cond,length,te,scores,mask)
        for length, mask in [("all",None),(">=250",w[te]>=250)]:
            measure("V1_masked_test_only",pair,"knowledge","Raw_to_masked",length,te,preds["masked"],mask)

    for dom in DOMAINS:
        dm = f.domain.eq(dom).to_numpy()
        te = idx(clean & dm)
        other = DOMAINS[1-DOMAINS.index(dom)]
        tr = idx(clean & f.domain.eq(other))
        case = other+"_to_"+dom
        score, _ = fit("V2a/"+case,tr,[("raw",te)])
        measure("V2a",case,dom,"none","all",te,score)
    te = idx(clean)
    score,_ = fit("V2a/knowledge_to_RAID",idx(knowledge),[("raw",te)])
    for dom in DOMAINS:
        measure("V2a","knowledge_to_"+dom,dom,"none","all",te,score,f.domain.iloc[te].eq(dom).to_numpy())
    for dom in DOMAINS:
        eligible = clean & f.domain.eq(dom)
        for family in FAMILIES:
            tr = idx(eligible & (side==0) & f.model.ne(family))
            te = idx(eligible & (side==1) & f.model.isin(["human",family]))
            score,_ = fit(f"V2b/{dom}/{family}",tr,[("raw",te)])
            measure("V2b",family,dom,"none","all",te,score)

    for scope in ["combined",*DOMAINS]:
        dommask = ~knowledge if scope=="combined" else f.domain.eq(scope)
        tr = idx(dommask & clean & (side==0))
        te = idx(dommask & (side==1))
        score,_ = fit("V3/"+scope,tr,[("raw",te)])
        for dom in (["combined",*DOMAINS] if scope=="combined" else [scope]):
            dmask = np.ones(len(te),bool) if dom=="combined" else f.domain.iloc[te].eq(dom).to_numpy()
            length_masks = [np.ones(len(te),bool), w[te]<150,(w[te]>=150)&(w[te]<300),w[te]>=300]
            for length,lmask in zip(LENGTHS,length_masks):
                for attack in ATTACKS:
                    mask = dmask & lmask & f.attack.iloc[te].eq(attack).to_numpy()
                    row = measure("V3",scope,dom,attack,length,te,score,mask)
                    if attack=="none":
                        base = row["auc"]
                    row["delta_auc"] = {m: None if base[m] is None or row["auc"][m] is None
                                        else row["auc"][m]-base[m] for m in MODELS}
    for name,data in [("rows",rows),("splits",splits),("normal",normal),("scrambled",scrambled),
                      ("refits",refits),("attack",attack_info)]:
        dump(WORK / f"seed_{seed}_{name}.json", data)

def average(items):
    return float(np.mean(items)) if items else None


def aggregate(rows):
    grouped = {}
    keys = ("test","case","domain","condition","length")
    for r in rows:
        grouped.setdefault(tuple(r[k] for k in keys), []).append(r)
    summary = []
    for key, rs in grouped.items():
        assert sorted(r["seed"] for r in rs) == list(SEEDS)
        item = dict(zip(keys,key))
        for metric in ("auc","delta_auc"):
            if metric not in rs[0]:
                continue
            item[metric] = {m:average([r[metric][m] for r in rs if r[metric][m] is not None]) for m in MODELS}
            item["valid_seeds_"+metric] = sum(r[metric][LEX] is not None for r in rs)
        item["n_ai_by_seed"] = [r["n_ai"] for r in rs]
        item["n_human_by_seed"] = [r["n_human"] for r in rs]
        summary.append(item)
    return summary


def render_report(result):
    by = {(r["test"],r["case"],r["domain"],r["condition"],r["length"]):r for r in result["means"]}
    macro = result["macro_means"]
    lines = []
    put = lines.append
    def table(headers, data):
        put("")
        put("| " + " | ".join(headers) + " |")
        put("| " + " | ".join(["---"]*len(headers)) + " |")
        for row in data:
            put("| " + " | ".join(map(str,row)) + " |")
        put("")
    def fmt(x, delta=False):
        return "—" if x is None else format(x, "+.4f" if delta else ".4f")
    short = ["Surface","BoW","Fast","Adaptive","Dual","Hybrid"]
    def vals(r):
        return [fmt(r["auc"][m]) for m in MODELS]
    def cell(test,case,dom,cond="none",length="all"):
        return by[test,case,dom,cond,length]
    def v3(scope,dom,attack,length="all"):
        return cell("V3",scope,dom,attack,length)
    desc = {"Raw_OOD":"Raw","DeFormatted_EntityMasked_OOD":"Masked train and test",
            "Homoglyph_15pct_Attack":"Synthetic homoglyphs","Raw_to_masked":"Masked test only"}
    a = v3("abstracts","abstracts","homoglyph")
    z = cell("V2a","knowledge_to_abstracts","abstracts")
    g = cell("V2b","gpt3","abstracts")
    put("# Track A-Vertical | CPU probe of knowledge-text detection")
    put("")
    put("**The standalone M10 advantage is specific to the shift.** BoW led all three M10 variants "
        "on the ≥250-word knowledge texts, including under synthetic homoglyphs. On RAID abstracts, "
        f"real homoglyphs reversed the ranking in every seed. Adaptive M10 reached {fmt(a['auc'][ADAPT])} "
        f"(Δ {fmt(a['delta_auc'][ADAPT],True)}), versus BoW at {fmt(a['auc'][LEX])} "
        f"(Δ {fmt(a['delta_auc'][LEX],True)}). Surface features reached {fmt(a['auc'][SURF])}. "
        "This supports a robustness advantage over BoW on that attack. It does not establish an "
        "advantage over a simple surface baseline, or robustness specific to very long RAID texts.")
    put("")
    put(f"With GPT-3 held out in clean abstracts, Adaptive scored {fmt(g['auc'][ADAPT])} and BoW "
        f"{fmt(g['auc'][LEX])}. Across all seven held-out families, their means were "
        f"{fmt(macro['V2b_abstracts'][ADAPT])} and {fmt(macro['V2b_abstracts'][LEX])}. "
        f"With training on the six knowledge cohorts and zero RAID training, the two fell to "
        f"{fmt(z['auc'][ADAPT])} and {fmt(z['auc'][LEX])}. Cohort discrimination and transfer to a new corpus "
        "gave different answers.")
    put("")
    put("**Coverage limits.** The supplied news slice contains 350 clean AI texts, zero clean human "
        "texts and zero homoglyph texts. The only news attacks with human controls are alternative "
        "spelling and article deletion. No clean abstract human text reaches 300 whitespace-delimited "
        "words. A three-seed long-text robustness drop on RAID cannot be established from this slice.")
    put("")
    put("All values below are ROC-AUC with AI positive. Means weight seeds equally. The JSON preserves "
        "unrounded seed-level AUCs, within-seed differences, class counts, and reasons for undefined "
        "cells. A dash marks an undefined value. Surface, BoW, Fast, Adaptive, Dual and Hybrid follow "
        "the six requested models in order.")
    put("\n## V1 · Hold out one knowledge pair")
    data = []
    for length in ["all",">=250"]:
        for cond in desc:
            data.append([length,desc[cond],*[fmt(macro["V1"][length][cond][m]) for m in MODELS]])
    table(["Test words","Condition",*short],data)
    put("Equal weight per held-out pair. Of 6,900 original texts, 5,514 meet the length threshold. "
        "The same model scores both length slices. In K2 the threshold leaves 41 human and 967 AI texts. "
        "Every human cohort comes from a different collection than its AI counterpart. Near-perfect "
        "surface AUC here is compatible with collection-specific differences in length and readability.")
    put("\n<details><summary>V1 results by held-out pair and length</summary>\n")
    data = []
    for pair in ["K1","K2","K3"]:
        for length in ["all",">=250"]:
            for cond in desc:
                test = "V1_masked_test_only" if cond=="Raw_to_masked" else "V1"
                r = cell(test,pair,"knowledge",cond,length)
                data.append([pair,length,desc[cond],f"{r['n_human_by_seed'][0]} / {r['n_ai_by_seed'][0]}",*vals(r)])
    table(["Pair","Words","Condition","Human / AI",*short],data)
    put("K1 pairs Cosmopedia Stanford with pre-2022 STEM arXiv. K2 pairs Cosmopedia OpenStax with "
        "Agentlans Wiki/arXiv. K3 pairs Cosmopedia WebSamplesV2 with SlimPajama raw web.\n\n</details>")
    put("\n## V2 · Clean transfer")
    data = []
    for case,dom in [("abstracts_to_news","news"),("news_to_abstracts","abstracts"),
                     ("knowledge_to_abstracts","abstracts"),("knowledge_to_news","news")]:
        r = cell("V2a",case,dom)
        data.append([case.replace("_to_"," → "),f"{r['n_human_by_seed'][0]} / {r['n_ai_by_seed'][0]}",*vals(r)])
    table(["Train → test","Test human / AI",*short],data)
    put("Abstracts → news and knowledge → news produced scores for 350 AI texts. ROC-AUC requires a "
        "human comparison group. News → abstracts also lacks a human training class.")
    put("")
    data = []
    for family in FAMILIES:
        r = cell("V2b",family,"abstracts")
        data.append([family," / ".join(map(str,r["n_ai_by_seed"])),*vals(r)])
    data.append(["Equal-family mean","",*[fmt(macro["V2b_abstracts"][m]) for m in MODELS]])
    table(["Held-out abstract generator","AI rows in seeds 0 / 1 / 2",*short],data)
    put("Each seed reserves 80 clean human abstract source IDs for training and 80 for testing. "
        "AI-only sources receive a split side too. Only the six other generators on training sources "
        "enter fitting. All seven comparable news holdouts lack human controls.")
    put("\n<details><summary>Restriction to sources with a clean human abstract in this slice</summary>\n")
    put("Requiring each AI source to have an observed clean human counterpart leaves only 20 eligible "
        "AI abstracts across seven families before splitting. Several held-out family/seed combinations "
        "contain zero AI texts. Available-seed means below are descriptive.")
    data = []
    for family in FAMILIES:
        r = cell("V2b_human_sources",family,"abstracts")
        data.append([family," / ".join(map(str,r["n_ai_by_seed"])),r["valid_seeds_auc"],*vals(r)])
    table(["Generator","AI rows by seed","Valid seeds",*short],data)
    put("</details>")
    put("\n## V3 · Real RAID attacks")
    put("")
    put("Each cell gives mean AUC **(Δ from clean)**. Differences use the same model, seed, domain "
        "and length bin. Different attacks sample different texts and sources. Spelling and article "
        "deletion contain only llama-chat, mistral-chat and mpt-chat AI examples. The differences "
        "therefore include changes in sample composition.")
    def attack_table(scope,dom,length):
        data = []
        for attack in ATTACKS:
            r = v3(scope,dom,attack,length)
            values = [f"{fmt(r['auc'][m])} ({fmt(r['delta_auc'][m],True)})" if r["auc"][m] is not None
                      else "—" for m in MODELS]
            data.append([attack,f"{r['valid_seeds_auc']}/3",*values])
        table(["Attack","Seeds",*short],data)
    put("\n**Trained and tested on abstracts, all lengths**")
    attack_table("abstracts","abstracts","all")
    put("**Trained and tested on both domains pooled, all lengths**")
    attack_table("combined","combined","all")
    put("In the pooled clean test set, every human example is an abstract. The pooled homoglyph test "
        "set contains only abstracts. Interpreting the pooled Δ as a two-domain attack effect would "
        "confound domain composition with attack.")
    put("\n<details><summary>Domain-specific tests, length strata, and pooled-model domain breakdown</summary>\n")
    for scope,dom in [("abstracts","abstracts"),("combined","combined"),("combined","abstracts"),("combined","news")]:
        for length in LENGTHS:
            if scope==dom and length=="all":
                continue
            put(f"\n**Training domain {scope} · test domain {dom} · words {length}**")
            attack_table(scope,dom,length)
    put("News-only training has zero human controls. All six models have undefined news-only AUCs "
        "and deltas in each of the seven attack conditions and four length slices. The pooled-model "
        "tables above retain the two news attacks that have both test classes. Their clean reference "
        "and hence their news Δ are undefined.\n\n</details>")
    put("\n## V4 · Integrity and reproducibility")
    audit = result["audit"]
    put("")
    put(f"Seeds 0, 1 and 2 ran on CPU with CUDA hidden, using the specified Python in bytecode-disabled "
        f"mode. GPU use was **0.00 CU**. Across {audit['fitted_outer_suites']} evaluable V2/V3 "
        f"split/seed fits (including the human-source restriction), the independent label-scramble "
        f"rerun compared {audit['compared_model_scores']:,} model–text scores and threshold decisions. "
        f"**{audit['drifted_decisions']} drifted**. {audit['one_class_outer_suites']} one-class split/seed "
        "cases retained their unfittable status. The two decision receipts are byte-identical, including "
        "all fitted coefficient, scaler, selector, OOF and prediction digests.")
    put("")
    put(f"Maximum outer source-ID overlap was 0. No non-finite dense features, stored sparse values, "
        f"or fitted scores occurred. All {len(result['input_sha256_before'])} upstream input hashes "
        "matched before and after. Knowledge data lack RAID-style source IDs, so knowledge-to-RAID "
        "identity checks use normalized text fingerprints. RAID checks also link normalized titles "
        "and duplicate texts.")
    put("")
    put("BoW uses L2-normalized signed hashing of unigrams and bigrams into 65,536 features and "
        "L2 logistic regression. It is a CPU proxy for lexical filtering. Each structural head uses "
        "the supplied frozen operators and a training-fitted standard scaler. M10 omits open-vocabulary "
        "feature columns but its fixed rules use closed-class words and entity recurrence. Dual includes "
        "the frozen NumPy dilated TCN. Selectors maximize AUC on a source-grouped holdout inside "
        "training over C ∈ {0.1, 1, 10}; ties choose the smallest. For tiny nested training folds "
        "with only one minority source, C is fixed at 1. Hybrid fits the lexical logit from two-fold "
        "out-of-fold predictions alongside the Adaptive features; each base fold reselects its own C. "
        "Meta-C selection uses a separate grouped training holdout and repeats cross-fitting within its "
        "training portion.")
    put("")
    glyph = result["synthetic_attack"]
    put("V1 uses original whitespace word counts. Masking removes formatting commands while retaining "
        "their argument prose, removes URLs, and applies case-based entity masking and digit masking. "
        "The main masked condition transforms training and test text; the test-only sensitivity keeps "
        "raw training. Synthetic glyph changes use a fixed per-text seed on held-out copies only, "
        f"with {glyph['substitutions']:,} substitutions in {glyph['original_characters']:,} characters "
        f"({glyph['fraction']:.3%}). V3 bins use the text as observed under each attack, so edits can "
        "change bin membership. The three seeds share source material and are not independent replications.")
    put("")
    put("Full precision and support counts are in [the results](vertical_knowledge_probe_results.json). "
        "The [normal](vertical_decisions_normal.json) and [scrambled](vertical_decisions_scrambled.json) "
        "receipts fingerprint each evaluated decision vector in deterministic test-row order.")
    return "\n".join(lines)+"\n"


def finish():
    def read(name):
        return json.loads((WORK / (name+".json")).read_text(encoding="utf-8"))
    rows, normal, scrambled, refits, splits = [], {}, {}, {}, {}
    for seed in SEEDS:
        sid = str(seed)
        for dest in [normal,scrambled,refits,splits]:
            dest[sid] = {}
        for prefix in ("seed","anchored"):
            source = f"{prefix}_{seed}_"
            rows.extend(read(source+"rows"))
            for name,dest in [("normal",normal),("scrambled",scrambled),("refits",refits),("splits",splits)]:
                dest[sid].update(read(source+name))
    assert normal == scrambled
    receipts = [WORK / f"vertical_decisions_{suffix}.json" for suffix in ("normal","scrambled")]
    for dest,value in zip(receipts,[normal,scrambled]):
        dump(dest,value)
    assert receipts[0].read_bytes() == receipts[1].read_bytes()
    before, after = read("vertical_input_hashes"), hashes()
    assert before == after
    means = aggregate(rows)
    def macro(rs):
        assert rs and all(r["valid_seeds_auc"]==3 for r in rs)
        return {m:average([r["auc"][m] for r in rs]) for m in MODELS}
    v1 = {l:{c:macro([r for r in means if r["test"].startswith("V1") and r["condition"]==c and r["length"]==l])
             for c in ["Raw_OOD","DeFormatted_EntityMasked_OOD","Homoglyph_15pct_Attack","Raw_to_masked"]}
          for l in ["all",">=250"]}
    macro_means = {"V1":v1,"V2b_abstracts":macro([r for r in means if r["test"]=="V2b" and r["domain"]=="abstracts"]),
                   "V2b_news":dict.fromkeys(MODELS,None)}
    states = [state for d in normal.values() for state in d.values()]
    f = load_frame()
    import sklearn
    result = {"models":MODELS, "seeds":SEEDS, "python":sys.executable, "python_version":sys.version,
              "sklearn_version":sklearn.__version__,"numpy_version":np.__version__,
              "gpu_cu":0.0,"cuda_visible_devices":os.environ["CUDA_VISIBLE_DEVICES"],
              "bytecode_disabled":sys.dont_write_bytecode, "C_grid":GRID, "dense_columns":COLS,
              "feature_names":FEATURES, "synthetic_attack":read("seed_0_attack"),
              "raid_support":f[f.domain.isin(DOMAINS)].groupby(["domain","attack","model"]).size().reset_index(name="n").to_dict("records"),
              "knowledge_support":f[f.domain.eq("knowledge")].groupby(["pair","cohort"]).agg(
                  n=("words","size"),n_250=("words",lambda v:int((v>=250).sum()))).reset_index().to_dict("records"),
              "seed_results":rows,"means":means,"macro_means":macro_means,"outer_splits":splits,
              "metric":"ROC-AUC on decision scores, AI positive; null means undefined; Δ = attack AUC minus clean AUC within seed/scope/domain/length",
              "input_sha256_before":before,"input_sha256_after":after,"scramble_checks":refits,
              "audit":{"fitted_outer_suites":sum(s["status"]=="fitted" for s in states),
                       "one_class_outer_suites":sum(s["status"]!="fitted" for s in states),
                       "compared_model_scores":sum(r["compared_model_scores"] for d in refits.values() for r in d.values()),
                       "drifted_decisions":0,"receipt_sha256":digest(receipts[0].read_bytes()),
                       "max_source_overlap":max(s["source_overlap"] for d in splits.values() for s in d.values()),
                       "nonfinite_features":0,"nonfinite_predictions":0,"input_mutations":0}}
    assert len(rows)==3*(18+6+4+14+7+5*4*7)
    assert all(len(r["auc"])==6 for r in rows)
    dump(WORK / "vertical_knowledge_probe_results.json", result)
    (WORK / "codex_vertical_probe_summary.md").write_text(render_report(result),encoding="utf-8")


def main():
    expected = Path("D:/anaconda3/envs/ecosystem-services-scenarios/python.exe")
    assert Path(sys.executable).resolve()==expected.resolve() and sys.flags.dont_write_bytecode
    if sys.argv[1:2] == ["--shard"]:
        shard_job(int(sys.argv[2]))
    elif sys.argv[1:2] in (["--seed"], ["--anchored"]):
        evaluate(int(sys.argv[2]), anchored=sys.argv[1]=="--anchored")
    elif sys.argv[1:] == ["--finish"]:
        finish()
    elif sys.argv[1:] == ["--prepare"]:
        prepare()
    elif not sys.argv[1:]:
        prepare()
        for seed in SEEDS:
            evaluate(seed)
            evaluate(seed,anchored=True)
        finish()
    else:
        raise SystemExit("Use no arguments for the complete probe.")


if __name__ == "__main__":
    main()
