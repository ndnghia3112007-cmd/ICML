"""Simulated populations for the one-sided-feedback experiments (all synthetic).

Every population is a finite pool of N items (v_i, L_i) where
  v_i in (0,1]  : label-free score after the probability-integral transform with
                  randomized tie-breaking (so a stream that samples the pool uniformly
                  has exactly Uniform coverage, F(v)=v up to 1/N), and
  L_i in [0,1]  : loss of the automated action.
Streams sample the pool i.i.d. with replacement, so population quantities
(Phi, tau*) are EXACT functions of the pool -- no Monte Carlo error in "truth".
"""
import numpy as np
import os
DATA = os.environ.get("JEV_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))


def _pit(raw_u, rng):
    """Probability-integral transform with random tie-breaking -> positions in (0,1]."""
    n = len(raw_u)
    order = np.lexsort((rng.random(n), raw_u))   # sort by raw score, ties at random
    v = np.empty(n)
    v[order] = (np.arange(n) + 1) / n
    return v


def ticket_router(n=200_000, n_dept=12, seed=0, return_raw=False):
    """Support-ticket router: a Choice question over n_dept departments.

    Mimics a System-One decision API: overconfident softmax outputs, probability
    reporting at 3 decimals with saturation at exactly 1.0 for very confident items
    (about half of all items), a confusable department pair (billing/refunds), and
    heterogeneous ticket clarity. Loss = 1{routed department != true department}.
    Score u = 1 - native Choice confidence = 1 - (p_max - 1/K)/(1 - 1/K).
    """
    rng = np.random.default_rng(seed)
    K = n_dept
    prior = 1.0 / np.arange(1, K + 1) ** 0.8          # Zipf-like department mix
    prior /= prior.sum()
    y = rng.choice(K, size=n, p=prior)
    clarity = rng.beta(1.8, 1.0, size=n)                # many clear tickets, a tail of vague ones
    logits = rng.normal(0.0, 1.0, size=(n, K))
    logits[np.arange(n), y] += 7.0 * clarity            # evidence for the true department
    # confusable pair (0 = billing, 1 = refunds): leak evidence to the twin
    twin = np.where(y == 0, 1, np.where(y == 1, 0, -1))
    m = twin >= 0
    logits[np.where(m)[0], twin[m]] += 3.0 * clarity[m] * rng.random(m.sum())
    # 2% misleading tickets: strong cue for a wrong department (confident errors)
    misl = rng.random(n) < 0.02
    wrong = (y + rng.integers(1, K, n)) % K
    idx = np.where(misl)[0]
    logits[idx, wrong[misl]] += 7.0 * rng.beta(2, 1, misl.sum()) + 7.0 * clarity[misl] * rng.random(misl.sum())
    logits *= 2.2                                       # overconfidence (temperature < 1)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p = np.round(p, 3)                                  # API reports 3 decimals
    pmax = p.max(1)
    pmax = np.where(pmax >= 0.995, 1.0, pmax)           # saturation: reported as exactly 1.0
    yhat = p.argmax(1)
    L = (yhat != y).astype(float)
    conf = (pmax - 1.0 / K) / (1.0 - 1.0 / K)
    raw_u = 1.0 - conf
    v = _pit(raw_u, rng)
    out = dict(name="TicketRouter", v=v, L=L, rhat=1.0 - pmax)
    if return_raw:
        out.update(raw_u=raw_u, pmax=pmax, y=y, yhat=yhat)
    return out


def ticket_workflow(n=200_000, seed=1):
    """Two-question workflow: department Choice + urgency Noul.

    Action = (route, priority). Loss = 1 if the department is wrong; 0.5 if the
    department is right but an urgent ticket is marked non-urgent (missed SLA); 0
    otherwise. Score = 1 - min(confidence_dept, |2 p_urgent - 1|) (a conservative
    composite of the two native confidences).
    """
    rng = np.random.default_rng(seed)
    base = ticket_router(n=n, seed=seed + 100, return_raw=True)
    urgent = rng.random(n) < 0.18
    sig = rng.normal(0, 1, n) + np.where(urgent, 2.2, -2.2)
    p_urg = 1 / (1 + np.exp(-1.6 * sig))
    p_urg = np.round(p_urg, 3)
    pred_urg = p_urg >= 0.5
    L = np.where(base["yhat"] != base["y"], 1.0, np.where(urgent & ~pred_urg, 0.5, 0.0))
    conf_d = 1 - base["raw_u"]
    conf_u = np.abs(2 * p_urg - 1)
    raw_u = 1 - np.minimum(conf_d, conf_u)
    v = _pit(raw_u, rng)
    # plug-in expected loss from the API's own probabilities (used only by control-variate methods)
    rhat = (1 - base["pmax"]) + 0.5 * base["pmax"] * np.where(pred_urg, 0.0, p_urg)
    return dict(name="TicketWorkflow", v=v, L=L, rhat=rhat)


def lowerbound_pair(n=400_000, eps=0.10, kappa=0.10, delta_gap=0.02, sign=+1, seed=2):
    """A two-point instance for the lower-bound argument (continuous uniform scores).

    r(u) = eps/2 + sign*Delta on [0,1/4]; eps on (1/4,1/2]; eps+kappa on (1/2,1].
    """
    rng = np.random.default_rng(seed)
    u = (np.arange(n) + rng.random(n)) / n
    r = np.where(u <= 0.25, eps / 2 + sign * delta_gap, np.where(u <= 0.5, eps, eps + kappa))
    L = (rng.random(n) < r).astype(float)
    # use exact conditional risk as the loss expectation for the population truth,
    # but realised Bernoulli losses for streams
    return dict(name=f"LB{'+' if sign > 0 else '-'}", v=(np.arange(n) + 1) / n, L=L, r=r)


def linear_risk(n=400_000, eps=0.10, seed=3):
    """Smooth instance r(u) = 4*eps*u (tau* = 1/2 in coverage units)."""
    rng = np.random.default_rng(seed)
    u = (np.arange(n) + 0.5) / n
    r = np.clip(4 * eps * u, 0, 1)
    L = (rng.random(n) < r).astype(float)
    return dict(name="LinearRisk", v=(np.arange(n) + 1) / n, L=L, r=r)


def truth(pop, eps):
    """Exact population Phi on the pool, coverage-indexed, and tau*.

    Returns a function Phi(tau) (vectorised) and tau*.
    If the pool carries exact conditional risks r, those define the truth
    (removing Bernoulli noise from the population definition)."""
    v, L = pop["v"], pop.get("r", pop["L"])
    order = np.argsort(v)
    vs, ls = v[order], L[order]
    cum = np.concatenate([[0.0], np.cumsum(ls - eps)]) / len(v)
    vgrid = np.concatenate([[0.0], vs])
    # Match the 1e-12 numerical zero tolerance used by unsafe-grid evaluation.
    ends = np.r_[0, np.flatnonzero(np.r_[vs[1:] != vs[:-1], True]) + 1]
    # A threshold includes an entire tied-score group, never only its prefix.
    feasible = ends[cum[ends] <= 1e-12]
    tau_star = vgrid[feasible.max()]

    def Phi(tau):
        idx = np.searchsorted(vs, tau, side="right")
        return cum[idx]
    return Phi, tau_star


def real_pool(name, model, seed=11):
    """Finite population from cross-fitted predictions on a public dataset
    (built by real_data.py). Loss = 1{prediction wrong}; score = 1 - native
    Choice confidence; rhat = 1 - p_max (the model's own error estimate)."""
    import os
    d = np.load(os.path.join(DATA, f"{name}_{model}.npz"))
    rng = np.random.default_rng(seed)
    K = int(d["K"]); pmax = d["pmax"]
    conf = (pmax - 1.0 / K) / (1.0 - 1.0 / K)
    v = _pit(1.0 - conf, rng)
    L = (d["yhat"] != d["y"]).astype(float)
    return dict(name=f"{name}-{model}", v=v, L=L, rhat=1.0 - pmax, pmax=pmax)


# ---------------------------------------------------------------------------------------
# Later additions: annotator-noise model, controlled drift, chronological real stream.
# ---------------------------------------------------------------------------------------
def civil_eta():
    """Per-item human-label noise for the civil pool from the annotator toxicity fractions:
    eta_i = P(one annotator's label != majority label) = min(p_i, 1 - p_i)."""
    import os
    tox = np.load(os.path.join(DATA, "civil_tox.npz"))["tox"]
    return np.minimum(tox, 1.0 - tox)


def drift_pool(pop, delta_risk, rho=0.5, eps=None, seed=5):
    """Controlled drift: a copy of `pop` in which every item with score v > rho * tau*(eps)
    (the less-confident part of the automatable region and all deferred items) gets an
    extra error with probability `delta_risk` (L' = max(L, Bern(delta_risk)); one fixed
    draw, so the new pool is again an exact finite population). The most confident
    rho*tau* share of the stream is untouched, so a smaller threshold stays safe."""
    rng = np.random.default_rng(seed)
    _, ts = truth(pop, eps)
    L = pop["L"].copy()
    hit = (pop["v"] > rho * ts) & (rng.random(len(L)) < delta_risk)
    L = np.where(hit, 1.0, L)
    out = dict(pop); out["L"] = L; out["name"] = pop.get("name", "") + f"+drift{delta_risk}"
    out.pop("r", None)
    return out


def civil_chrono_windows(n_windows=8, seed=13):
    """Chronological CivilComments deployment (built by real_data.build_civil_chrono) cut
    into `n_windows` consecutive equal-count time windows. Scores are put on ONE common
    scale: the randomised probability-integral transform fitted on window 1 (so coverage is
    exactly uniform in window 1 and whatever the later discourse makes it afterwards).
    Returns a list of pools (v, L, rhat, eta, t_start, t_end) in time order."""
    import os
    d = np.load(os.path.join(DATA, "civil_chrono.npz"))
    rng = np.random.default_rng(seed)
    pmax, yhat, y, tox, ts = d["pmax"], d["yhat"], d["y"], d["tox"], d["ts"]
    n = len(y)
    conf = (pmax - 0.5) / 0.5
    u = 1.0 - conf
    edges = np.linspace(0, n, n_windows + 1).astype(int)
    ref = np.sort(u[edges[0]:edges[1]])
    N1 = len(ref)
    lo = np.searchsorted(ref, u, side="left"); hi = np.searchsorted(ref, u, side="right")
    v = (lo + rng.random(n) * (hi - lo)) / N1
    v = np.clip(v, 1.0 / N1, 1.0)
    L = (yhat != y).astype(float)
    pools = []
    for j in range(n_windows):
        a, b = edges[j], edges[j + 1]
        pools.append(dict(name=f"civil-chrono-w{j+1}", v=v[a:b], L=L[a:b], rhat=1.0 - pmax[a:b],
                          eta=np.minimum(tox[a:b], 1 - tox[a:b]), t_start=int(ts[a]), t_end=int(ts[b - 1]),
                          err=float(L[a:b].mean()), pos=float(y[a:b].mean())))
    return pools
