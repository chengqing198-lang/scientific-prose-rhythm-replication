"""Pure standard-library inference for a fitted gate and a pre-pooling state sequence."""
import json
import math
from pathlib import Path


def load_parameters(path=None):
    """Load the fitted length gate and specificity thresholds."""
    return json.loads(Path(path or Path(__file__).resolve().parents[1].joinpath("prose_shield_v22_router.json")).read_text(encoding="utf8"))


def route_logit(n, wild_logit, scalar_logit, stack_logit, parameters):
    """Blend the discrete and full-stack logits at the observed sentence count."""
    if n >= 72:
        return stack_logit
    p = parameters["short_model"]
    scalar_residual = scalar_logit - (p["length_intercept"] + p["length_slope"] * math.log(max(n, 1)))
    short = p["intercept"] + p["wild"] * wild_logit + p["scalar"] * scalar_residual
    if n <= 24:
        return short
    w = max(0.0, (n - 24) / 48)
    return (1-w)*short + w*stack_logit


def probability(logit):
    """Compute the logistic function without overflow."""
    e = math.exp(-abs(logit))
    return 1/(1+e) if logit >= 0 else e/(1+e)


def route_probability(n, wild_logit, scalar_logit, stack_logit, stack_probability, parameters):
    """Return the calibrated model score, preserving the native long-text probability."""
    return stack_probability if n >= 72 else probability(route_logit(n, wild_logit, scalar_logit, stack_logit, parameters))


def cutoff(n, parameters, nominal=1):
    """Return the reference cutoff for the specified sentence count and nominal rate."""
    if n < 4:
        raise ValueError("Length-specific cutoffs require at least four sentences")
    name = "4-15" if n < 16 else "16-31" if n < 32 else "32-63" if n < 64 else "64-9999"
    return parameters["thresholds"][name][f"threshold_{nominal}pct"]


def prefix_scalar_features(seq, n):
    """20 production-forest inputs for the router short branch, from 12 raw channels.

    Use this on a valid prefix, then pass the result to the frozen scalar forest.
    The full stack uses the scalar inputs from the document extractor.
    """
    if n < 1 or len(seq) != 12 or n > min(map(len,seq)):
        raise ValueError("Expected nonempty, unpadded prefix length and 12 channels")
    from statistics import fmean
    def mean(a): return fmean(a)
    def sd(a):
        u=mean(a)
        return math.sqrt(mean((v-u)**2 for v in a))
    def counts(k,factor):
        return [round(float(v)*w/factor) for v,w in zip(seq[k],words)]
    words=[round(float(v)*25) for v in seq[0][:n]]
    mu=mean(words)
    std=sd(words)
    nan=float("nan")
    ac=alt=slope=nan
    if n>=2:
        left,right=words[:-1],words[1:]
        sm=sd(left)*sd(right)
        if sm:
            lm,rm=mean(left),mean(right)
            ac=mean((a-lm)*(b-rm) for a,b in zip(left,right))/sm
        alt=mean(abs(a-b)/(a+b) for a,b in zip(left,right))
    power=[]
    for k in range(1,n//2+1):
        phase=2*math.pi*k/n
        real=sum((w-mu)*math.cos(phase*j) for j,w in enumerate(words))
        imag=sum((w-mu)*math.sin(phase*j) for j,w in enumerate(words))
        power.append((real*real+imag*imag)*(1 if 2*k==n else 2))
    total=sum(power)
    fft=sum(v for k,v in enumerate(power,1) if 4*k>=n)/total if total else nan
    chain=[round(float(v)*5) for v in seq[4][:n]]
    clause,clusters=counts(6,20),counts(7,20)
    overload=nan if any(a>=3 and b<3 for a,b in zip(clause,clusters)) else mean(b>=3 for b in clusters)
    z=[0.]*n
    for k in (0,3,4,5,6,7,8):
        col=list(map(float,seq[k][:n]))
        center,scale=mean(col),sd(col)
        if scale>1e-12:
            for j,v in enumerate(col):z[j]+=(v-center)/scale/7
    if n>=2:
        grid=[j/(n-1)-.5 for j in range(n)]
        slope=sum(a*b for a,b in zip(grid,z))/sum(a*a for a in grid)
    return [mu,std,std/mu,mean(w<=16 for w in words),mean(8<=w<=16 for w in words),
            mean(20<=w<=32 for w in words),ac,alt,fft,sum(counts(3,1/7))/sum(words),
            mean(chain),mean(v>3 for v in chain),100*sum(counts(5,1))/sum(words),mean(clause),
            mean(clusters),overload,slope,mean(z[:2]),mean(counts(9,20)),mean(counts(10,20))]


def localize(states, delta_l1):
    """Rows are valid sentence states, in order. Return normalized split locations."""
    n = len(states)
    if n < 4 or len(delta_l1) != 15:
        raise ValueError("Need four valid states and 15 adjacent block distances")
    total = list(map(sum, zip(*states)))
    left = [0.] * len(total)
    scores = {}
    for t, row in enumerate(states, 1):
        left = [a+b for a,b in zip(left,row)]
        if max(2, int(.1*n)) <= t <= min(n-2, math.ceil(.9*n)):
            scores[t] = math.sqrt(n/(t*(n-t)) * sum((a-t*b/n)**2 for a,b in zip(left,total)))
    cs = max(scores, key=scores.get)
    block = 1 + max(range(15), key=delta_l1.__getitem__)
    def ensemble(t):
        u = min(15., max(1., 16*t/n))-1
        lo = int(u)
        z = delta_l1[lo] + (u-lo)*(delta_l1[min(lo+1,14)]-delta_l1[lo])
        return scores[t]/max(max(scores.values()),1e-20) + z/max(max(delta_l1),1e-20)
    best = cs if n < 48 else max(scores,key=ensemble)
    return {"cusum": cs/n, "block": block/16, "hybrid": best/n}

