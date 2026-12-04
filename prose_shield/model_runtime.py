"""CPU manuscript inference and integrated gradients of the structural logit."""
import json
from pathlib import Path
import numpy as np
import torch

from .dual_scale import ARTIFACT_NAME, scalar_logits, sequence_inputs, stack_logit, thresholds
from . import length_router
from .network import ProseShieldHardenedNet
from .documents import read_document, narrative_sentences
from .rhythm_features import extract, CHANNELS, SCALAR_FEATURES
from .tcn_block_attention import ES, FULL, TCN_BlockAttn, block_continuity_diagnostics

ADVICE = ("Check sentence length.", "Check the sequence of short claims.", "Review adjacent sentence lengths.",
          "Consider simpler wording.", "Unpack the stacked nouns.", "Try a finite verb.",
          "Check clause boundaries.", "Explain the quantities in context.", "Define abbreviations.",
          "Check dependent clauses.", "Review nested prepositions.", "Review the section opening and close.")


def _restore(model, state):
    model.load_state_dict(state)
    return model.eval()


def _sequence_model(component):
    return _restore(TCN_BlockAttn(component["variant"]), component["state_dict"])


@torch.no_grad()
def _dual_scores(f, wild_inputs, bundle, wild, uniform, matched):
    grid = torch.from_numpy(f.uniform[None])
    grid_mask = torch.ones((1, grid.shape[-1]), dtype=torch.bool)
    deconf = grid.clone()
    deconf[:, 11] = 0
    inputs = sequence_inputs(deconf, grid_mask, bundle["uniform_deconf_seq"])
    seq_logit = uniform(*inputs)
    stack = bundle["stack_3comp"]
    scalar = scalar_logits(stack["scalar_forest"], [[f.metrics[k] for k in SCALAR_FEATURES]])
    combined = stack_logit(stack, seq_logit, matched(grid, grid_mask), scalar)
    return wild(*wild_inputs), seq_logit, combined


def initialize_checkpoint(path, calibration_docs):
    """Write deterministic offline fixtures and calibrate each score on the supplied texts."""
    from human_cadence.corridors import load_profile
    path = Path(path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(712)
        models = {k: ProseShieldHardenedNet(k == "v2").eval() for k in ("v1", "v2", "endpoint")}
        wild, uniform = TCN_BlockAttn(ES).eval(), TCN_BlockAttn(FULL).eval()
    bundle = dict(version="2.1", status="local_fixture")
    for name, net, variant in (("wild_seq_es", wild, ES), ("uniform_deconf_seq", uniform, FULL)):
        mean = torch.linspace(-.1, .1, 12).view(1, 12, 1)
        scale = torch.linspace(.8, 1.2, 12).view(1, 12, 1)
        if name == "uniform_deconf_seq":
            mean[:, 11], scale[:, 11] = 0, 1
        bundle[name] = dict(variant=variant, state_dict=net.state_dict(), mean=mean, scale=scale,
                            selected_epoch=0, training_n=0)
    # A three-node scalar tree exercises the same numeric and missing-value paths as production.
    forest = dict(feature=torch.tensor([[0, 0, 0]]), threshold=torch.tensor([[20., 0., 0.]]),
                  left=torch.tensor([[1, 1, 2]]), right=torch.tensor([[2, 1, 2]]),
                  missing_left=torch.tensor([[True, False, False]]), value=torch.tensor([[0., -.3, .3]]),
                  baseline=0., max_depth=1)
    bundle["stack_3comp"] = dict(mean=torch.zeros(3, dtype=torch.float64), scale=torch.ones(3, dtype=torch.float64),
                                coefficients=torch.tensor([0., .5, .3, .2], dtype=torch.float64),
                                matched_state_dict=models["v2"].state_dict(), scalar_forest=forest)
    legacy_scores, dual_scores = [], []
    with torch.no_grad():
        for doc in calibration_docs:
            f = extract(doc)
            x, mask = torch.from_numpy(f.seq[None]), torch.from_numpy(f.mask[None])
            legacy_scores.append(models["v2"](x, mask).sigmoid().item())
            inputs = sequence_inputs(x, mask, bundle["wild_seq_es"])
            logits = _dual_scores(f, inputs, bundle, wild, uniform, models["v2"])
            dual_scores.append(tuple(value.sigmoid().item() for value in logits))
    calibration = dict(status="local_fixture", **thresholds(legacy_scores), domains={d: load_profile(d) for d in
                       ("EcoEnv", "BioMed", "PhysEng", "CompAI", "EarthHydro", "EconSoc")})
    for key, scores in zip(("wild_seq_es", "uniform_deconf_seq", "stack_3comp"), zip(*dual_scores)):
        bundle[key].update(thresholds(scores))
    torch.save({k: v.state_dict() for k, v in models.items()}, path)
    path.with_name("domain_6_calibration.json").write_text(json.dumps(calibration), encoding="utf8")
    torch.save(bundle, path.with_name(ARTIFACT_NAME))


def _attributions(net, inputs, doc):
    x, mask, *extra = inputs
    steps = 32
    scaled = (x*((torch.arange(steps)[:,None,None]+.5)/steps)).requires_grad_()
    grad, = torch.autograd.grad(net(scaled, mask.expand(steps, -1),
                                    *(t.expand(steps, -1, -1) for t in extra)).sum(), scaled)
    ig = (grad.mean(0)*x[0]).detach().numpy().T
    sentences = narrative_sentences(doc)[:int(mask.sum())]
    by_section,windows = {},[]
    for i,(role,paragraph,s) in enumerate(sentences):
        strength = np.abs(ig[i])
        by_section.setdefault(role,[]).append(float(strength.sum()))
        windows.append(dict(section=role,paragraph=paragraph,sentence_number=i+1,text=s,
                            attribution=ig[i].tolist(),magnitude=float(strength.sum()),
                            explanation=ADVICE[strength.argmax()]))
    return dict(section_anomaly={k:float(np.mean(v)) for k,v in by_section.items()},
                top_windows=sorted(windows,key=lambda r:-r["magnitude"])[:5])


def scan(path, discipline, artifact, architecture="dual_scale"):
    if architecture not in ("auto", "dual_scale", "v2", "v2_2"):
        raise ValueError(f"Unknown architecture {architecture}")
    artifact = Path(artifact)
    dual_path = artifact.with_name(ARTIFACT_NAME)
    router_path = artifact.with_name("prose_shield_v22_router.json")
    if architecture == "v2_2" and not router_path.is_file():
        raise FileNotFoundError(f"Length-routing parameters required: {router_path}")
    if (architecture in ("dual_scale", "v2_2") or router_path.is_file()) and not dual_path.is_file():
        raise FileNotFoundError(f"Dual-scale checkpoint required: {dual_path}")
    calibration = json.loads(artifact.with_name("domain_6_calibration.json").read_text(encoding="utf8"))
    if discipline not in calibration["domains"]:
        raise ValueError(f"Unknown discipline {discipline}")
    doc = read_document(path, discipline)
    f = extract(doc)
    x, mask = torch.from_numpy(f.seq[None]), torch.from_numpy(f.mask[None])
    states = torch.load(artifact, map_location="cpu", weights_only=True)
    net = _restore(ProseShieldHardenedNet(True), states["v2"])
    endpoint = _restore(ProseShieldHardenedNet(False), states["endpoint"])
    with torch.no_grad():
        score = net(x, mask).sigmoid().item()
        eta = endpoint(x, mask).sigmoid().item()
    report = dict(proshield_prob=score, estimated_llm_mixture_eta=eta, calibration_status=calibration["status"],
                  non_anglo_safe_verdict_1pct_fpr=score > calibration["threshold_1pct"],
                  non_anglo_safe_verdict_5pct_fpr=score > calibration["threshold_5pct"], channels=CHANNELS)
    inputs = (x, mask)
    if dual_path.is_file():
        bundle = torch.load(dual_path, map_location="cpu", weights_only=True)
        wild_component = bundle["wild_seq_es"]
        uniform_component = bundle["uniform_deconf_seq"]
        stack = bundle["stack_3comp"]
        wild = _sequence_model(wild_component)
        uniform = _sequence_model(uniform_component)
        matched = _restore(ProseShieldHardenedNet(True), stack["matched_state_dict"])
        wild_inputs = sequence_inputs(x, mask, wild_component)
        wild_logit, uniform_logit, full_logit = _dual_scores(f, wild_inputs, bundle, wild, uniform, matched)
        wild_prob, uniform_prob, stack_prob = (v.sigmoid().item() for v in (wild_logit, uniform_logit, full_logit))
        report.update(dual_scale_wild_prob=wild_prob, dual_scale_deconf_seq_prob=uniform_prob,
                      dual_scale_stack_prob=stack_prob,
                      inter_block_continuity=block_continuity_diagnostics(wild, *wild_inputs))
        for rate in ("1pct", "5pct"):
            cutoff = f"threshold_{rate}"
            report[f"dual_scale_non_anglo_verdict_{rate}_fpr"] = wild_prob > wild_component[cutoff]
            report[f"dual_scale_deconf_seq_verdict_{rate}_fpr"] = uniform_prob > uniform_component[cutoff]
            report[f"dual_scale_stack_verdict_{rate}_fpr"] = stack_prob > stack[cutoff]
        if router_path.is_file():
            parameters = length_router.load_parameters(router_path)
            n = int(mask.sum().item())
            adaptive = stack_prob
            if n < parameters["gate"]["stack_from"]:
                features = length_router.prefix_scalar_features(f.seq, n)
                short_scalar = scalar_logits(stack["scalar_forest"], [features]).item()
                adaptive = length_router.route_probability(n, wild_logit.item(), short_scalar,
                                                          full_logit.item(), stack_prob, parameters)
            locations = dict.fromkeys(("cusum", "block", "hybrid"))
            if n >= 4:
                with torch.no_grad():
                    states = wild.sentence_states(*wild_inputs[:2])[0, :, :n].T.tolist()
                locations = length_router.localize(states, report["inter_block_continuity"]["delta_l1_15"])
            report.update(adaptive_v22_prob=adaptive,
                          adaptive_1pct_flag=adaptive > length_router.cutoff(max(4, n), parameters, 1),
                          adaptive_5pct_flag=adaptive > length_router.cutoff(max(4, n), parameters, 5),
                          change_point_localization=locations)
        if architecture != "v2":
            net, inputs = wild, wild_inputs
    report["primary_backbone"] = type(net).__name__
    report.update(_attributions(net, inputs, doc))
    return report
