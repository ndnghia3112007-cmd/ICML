"""Vectorised simulator for selective automation under one-sided feedback.

Simulates S independent streams at once. Thresholds live on a fixed coverage grid
tau_k = k/K (k = 0..K). Population truth (Phi, tau*) is exact (populations.truth).

Certification (all certifying online methods): for every grid point tau_k a mixture
e-process  W_t(tau_k) = (1/|Lambda|) sum_lambda prod_s (1 - lambda * zeta_s(tau_k)),
with increments zeta_s in [-1,1] whose conditional mean is (weight) * Phi(tau_k).
Lambda = {2^-1,...,2^-J} with J = 20 FIXED (independent of the horizon; valid for any
T <= 2^40). Two certification rules:
  * union  (Audit-and-Climb):     certify tau_k once W >= K/delta        (thm:safety)
  * fixed sequence (AC-FS):       certify tau_k once W >= 1/delta AND every grid point
                                  tau_j, k0 <= j < k, is certified       (thm:fs)
Thresholds are recomputed every B = 100 rounds (fixed, independent of T).

Increments
  plain : zeta = w (L-eps) 1{V<=tau} O / pi(V)                 mean  w Phi
  cv    : zeta = (w/2)[(rhat(V)-eps) + (L-rhat(V)) O/pi(V)] 1{V<=tau}   mean (w/2) Phi
with predictable w <= min_v pi(v); rhat is a FIXED label-free risk predictor (the
model's own 1 - p_max), so the control-variate term is observed for every item.
"""
import numpy as np
from scipy.stats import binom

J_FIX = 20
B_FIX = 100


def lambdas(J=J_FIX):
    return 0.5 ** np.arange(1, J + 1)

def grid_bins(v, K):
    """Smallest grid point >= each score, using the same comparison as deployment."""
    return np.searchsorted(np.arange(K + 1) / K, v, side="left")


class EProc:
    """Mixture e-process for all grid points of all streams."""

    def __init__(self, S, K, delta, fs_k0=None, thresh=None):
        self.lam = lambdas()
        self.L = len(self.lam)
        self.S, self.K = S, K
        self.logw = np.zeros((S, K + 1, self.L))
        self.fs_k0 = fs_k0
        thr = np.log(1.0 / delta) if fs_k0 is not None else np.log(K / delta)
        self.thresh = thr if thresh is None else thresh
        self.raw = np.zeros((S, K + 1), dtype=bool)

    def reset(self, which):
        """Restart the e-processes of the streams in boolean mask `which` (drift monitoring)."""
        self.logw[which] = 0.0
        self.raw[which] = False

    def update(self, zeta, bins, mask):
        """zeta, bins, mask: (S, B). bins = smallest grid index k with tau_k >= v."""
        S, K, L = self.S, self.K, self.L
        if not mask.any():
            return
        s_idx = np.broadcast_to(np.arange(S)[:, None], zeta.shape)[mask]
        b = bins[mask]
        z = zeta[mask]
        contrib = np.log1p(-np.outer(z, self.lam))                 # (n_obs, L)
        flat = (s_idx * (K + 1) + b)[:, None] * L + np.arange(L)[None, :]
        add = np.bincount(flat.ravel(), weights=contrib.ravel(), minlength=S * (K + 1) * L)
        self.logw += np.cumsum(add.reshape(S, K + 1, L), axis=1)  # item affects all tau_k >= v
        m = self.logw.max(axis=2)
        mix = m + np.log(np.exp(self.logw - m[..., None]).sum(axis=2)) - np.log(L)
        self.raw |= mix >= self.thresh                             # crossing is permanent (Ville)

    def best_at(self, thr):
        """Largest grid point whose CURRENT mixture value is >= thr (a fixed-n test; not
        permanent). Used by the doubling-trick batch calibrator, which re-tests at level
        delta_j on the pooled sample at the start of every epoch."""
        m = self.logw.max(axis=2)
        mix = m + np.log(np.exp(self.logw - m[..., None]).sum(axis=2)) - np.log(self.L)
        cert = mix >= thr; cert[:, 0] = True
        return self.K - np.argmax(cert[:, ::-1], axis=1)

    def best(self):
        K = self.K
        if self.fs_k0 is None:
            cert = self.raw.copy(); cert[:, 0] = True
            return K - np.argmax(cert[:, ::-1], axis=1)
        ok = self.raw[:, self.fs_k0:]
        allok = ok.all(1)
        first_fail = np.argmin(ok, axis=1)                         # first non-certified in sequence
        last = np.where(allok, K, self.fs_k0 + first_fail - 1)
        return np.where(last >= self.fs_k0, last, 0)


def ltt_fs_threshold(v, Lc, eps, K, delta, k0, binary):
    """Offline Learn-then-Test with FIXED-SEQUENCE testing (increasing tau from k0).
    H_k: R(tau_k) > eps. p-value: exact binomial (binary loss) or Hoeffding (bounded).
    v, Lc: (S, n). Returns certified grid index per stream (0 if the first test fails)."""
    S, n = v.shape
    bins = grid_bins(v, K)
    cnt = np.zeros((S, K + 1)); err = np.zeros((S, K + 1))
    np.add.at(cnt, (np.arange(S)[:, None].repeat(n, 1), bins), 1.0)
    np.add.at(err, (np.arange(S)[:, None].repeat(n, 1), bins), Lc)
    cnt = np.cumsum(cnt, 1); err = np.cumsum(err, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if binary:
            p = binom.cdf(err, np.maximum(cnt, 1), eps)
        else:
            rh = err / np.maximum(cnt, 1)
            p = np.where(rh < eps, np.exp(-2 * cnt * (eps - rh) ** 2), 1.0)
    p = np.where(cnt > 0, p, 1.0)
    rej = p[:, k0:] <= delta
    allr = rej.all(1)
    first_fail = np.argmin(rej, axis=1)
    last = np.where(allr, K, k0 + first_fail - 1)
    return np.where(last >= k0, last, 0)


def n_star_prop(eps, c, T, delta, K, kappa):
    """n* of Prop. 10 evaluated at horizon T and level delta (lbar = log(2 K T^2 J / delta))."""
    lb = np.log(2 * K * T ** 2 * J_FIX / delta)
    return int(np.ceil((3.5 / kappa * np.sqrt(eps * lb) * T / c) ** (2 / 3)))


def naive_ok(S_sum, Q_sum, lg):
    """Fixed-n empirical-Bernstein certificate at log-level lg, recomputed from scratch."""
    ok = S_sum + np.sqrt(2 * Q_sum * lg) + 7 * lg / 3 <= 0
    ok[:, 0] = True
    return ok


def _phase_setup(pop, eps, K, Phi, tau_star, noise_item=None):
    """Exact population quantities of one pool (one phase of a possibly drifting stream)."""
    v_pool = pop["v"]
    has_r = "r" in pop
    L_pool = pop["r"] if has_r else pop["L"]
    grid = np.arange(K + 1) / K
    phi_grid = Phi(grid)
    F_grid = np.searchsorted(np.sort(v_pool), grid, side="right") / len(v_pool)   # exact coverage
    with np.errstate(divide="ignore", invalid="ignore"):
        R_grid = np.where(F_grid > 0, eps + phi_grid / np.maximum(F_grid, 1e-12), 0.0)
    rhat_pool = pop.get("rhat", np.full(len(v_pool), eps))
    order = np.argsort(v_pool)
    mv = np.sqrt(np.clip(rhat_pool, 1e-4, 1) * np.clip(1 - rhat_pool, 0, 1))
    pref = np.concatenate([[0.0], np.cumsum(mv[order])])
    cnt_le = np.searchsorted(v_pool[order], grid, side="right")
    return dict(v=v_pool, bins=grid_bins(v_pool,K), L=L_pool, has_r=has_r, rhat=rhat_pool, N=len(v_pool), phi=phi_grid,
                coverage=F_grid, oracle_coverage=float(np.searchsorted(np.sort(v_pool),tau_star,side="right")/len(v_pool)),
                unsafe=phi_grid > 1e-12, R=R_grid, tau_star=tau_star,
                mean_m_le=np.where(cnt_le > 0, pref[cnt_le] / np.maximum(cnt_le, 1), 1.0),
                mean_m_all=mv.mean(),
                eta=None if noise_item is None else np.asarray(noise_item, dtype=float))


def run(pop, eps, T, S, method, c=1.0, K=200, delta=0.05, seed=0, params=None,
        Phi=None, tau_star=None, record=False, noise=0.0, noise_mode="sym", B=B_FIX,
        noise_item=None, noise_cal=False, phases=None):
    """Run `method` on S streams of length T. Returns dict of per-stream metrics.

    Cost accounting (Definition 1, extended): positive-part shortfall + c * (labels of
    non-deferred items) + 1 * (exploratory deferrals of automatable items).

    Additive extensions (later extension; defaults reproduce the earlier behaviour exactly):
      noise_item : per-pool-item flip probability eta_i of the human label on deferred items
                   (empirical annotator model; overrides the scalar `noise`).
      noise_cal  : if True, labels BOUGHT by batch calibrators (ltt, ltt_fs, *_dbl, *_dblf, ac_warm) carry
                   the same noise as deferral labels ("deferral-quality" bought labels); if False
                   they are clean ("audit-quality").
      phases     : drifting stream = list of dicts {t, pop, Phi, tau_star[, noise_item]} with
                   increasing start rounds t (first t = 0); from round t the stream samples
                   i.i.d. from that phase's pool and the phase's truth is used for accounting.
    New methods:
      ac_trusted(_fs): certify from TRUSTED (paid) audit labels only. Every item, deferred or
                   not, is audited w.p. q_t = min(1, gamma t^{-1/3}); the free deferral label
                   (possibly noisy) and the model's own rhat only enter as a predictable
                   control-variate predictor g, so the increment
                   zeta = (q/2)[(g - eps) + (L - g) O/q] 1{V<=tau_k}  (in [-1,1], mean (q/2)Phi)
                   satisfies thm:safety whatever the deferral-label noise. All audits cost c.
      ac_debias(_fs): known-noise debiasing of deferral labels. Symmetric eta:
                   Ltilde = (L_obs - eta)/(1 - 2 eta), |Ltilde - eps| <= M = (1-eta)/(1-2eta);
                   missed errors: Ltilde = L_obs/(1-eta), M = 1/(1-eta). Increments are divided
                   by M, so zeta in [-1,1] with mean (q/M) Phi: thm:safety applies unchanged.
      ac_mon, ac_fs_mon: AC / AC-FS with a change monitor. A second e-process per grid point
                   tests H0': Phi(tau_k) <= 0 (increments -zeta); when the one at the operated
                   threshold exceeds 1/delta the stream resets (all e-processes cleared,
                   tau_t = 0, audit clock restarted). Validity: thm:safety per segment.
      ltt_dblf, ltt_fs_dblf: doubling-trick batch calibrator with FRESH labels. Epoch j = 1,2,...
                   has length B 2^j; at its start n_j = min{B 2^j, max(10, ceil(n_coef (B 2^j)^{2/3}))}
                   labels are bought (clean unless noise_cal) from the CURRENT distribution and a
                   threshold is certified at delta_j = delta/(j(j+1)) (union e-process / LTT-FS),
                   then fixed for the epoch. Anytime and T^{2/3}; label cost about 1/(1-2^{-2/3})
                   times one shot at a known horizon. Tracks drift (every epoch re-samples).
      ltt_dbl, ltt_fs_dbl: doubling-trick batch calibrator with a POOLED sample (horizon-free
                   analogue of ltt/ltt_fs): epoch j covers [T1(2^j-1), T1(2^{j+1}-1)); at its start
                   the pooled calibration sample is topped up to n*(T1 2^j, delta_j) labels (Prop. 10,
                   n_star_prop) with delta_j = delta/((j+1)(j+2)) and the threshold is re-certified on
                   the pooled sample at level delta_j (union e-process / LTT-FS) and held fixed.
      ltt_cap, ltt_fs_cap: aliases of ltt / ltt_fs (the driver caps n_cal at T_min/2); the output
                   row carries the alias name."""
    params = params or {}
    label = method                                   # name recorded in the output
    method = {"ltt_cap": "ltt", "ltt_fs_cap": "ltt_fs"}.get(method, method)
    rng = np.random.default_rng(seed)
    if phases is None:
        phases = [dict(t=0, pop=pop, Phi=Phi, tau_star=tau_star, noise_item=noise_item)]
    ph_list = [_phase_setup(p["pop"], eps, K, p["Phi"], p["tau_star"], p.get("noise_item"))
               for p in phases]
    ph_start = [int(p["t"]) for p in phases]
    cur = ph_list[0]
    v_pool, L_pool, has_r = cur["v"], cur["L"], cur["has_r"]
    binary = has_r or np.all((pop["L"] == 0) | (pop["L"] == 1))
    rhat_pool = cur["rhat"]
    N = cur["N"]
    grid = np.arange(K + 1) / K
    phi_grid = cur["phi"]; unsafe_grid = cur["unsafe"]; R_grid = cur["R"]; tau_star = cur["tau_star"]
    eta_pool = cur["eta"]
    nb = int(np.ceil(T / B))
    k0 = params.get("k0", K // 4)
    mean_m_le, mean_m_all = cur["mean_m_le"], cur["mean_m_all"]
    FLOOR = 0.2

    base = method
    mon = method.endswith("_mon")
    if mon: base = method[:-4]
    fs = base in ("ac_fs", "ac_trusted_fs", "ac_debias_fs")
    trusted = base in ("ac_trusted", "ac_trusted_fs")
    debias = base in ("ac_debias", "ac_debias_fs")
    dblf = base in ("ltt_dblf", "ltt_fs_dblf")          # fresh-label doubling calibrator
    dbl = method in ("ltt_dbl", "ltt_fs_dbl")           # pooled doubling calibrator
    ep = EProc(S, K, delta, fs_k0=k0 if fs else None)
    det = EProc(S, K, delta, thresh=np.log(1.0 / delta)) if mon else None
    k_cur = np.zeros(S, dtype=int)
    short = np.zeros(S); audits = np.zeros(S); explore = np.zeros(S)
    auto = np.zeros(S); auto_err = np.zeros(S)
    unsafe_any = np.zeros(S, dtype=bool); unsafe_rounds = np.zeros(S); max_excess = np.zeros(S)
    # drift bookkeeping (relative to the start of the second phase, if any)
    nu = ph_start[1] if len(ph_start) > 1 else None
    for p in phases:                                       # a phase may be marked as "the change" (nu)
        if p.get("mark"): nu = int(p["t"])
    unsafe_post = np.zeros(S); max_excess_post = np.zeros(S); audits_post = np.zeros(S)
    delay = np.full(S, np.nan); resets = np.zeros(S)
    alarm_delay = np.full(S, np.nan); last_unsafe_end = np.zeros(S)
    excess_integral = np.zeros(S); positive_after = np.zeros(S, dtype=bool)
    clock = np.zeros(S)                                    # audit-clock origin per stream (monitoring resets it)
    traj = []
    gamma = params.get("gamma", 1.0)
    cv = base in ("ac_cv", "ac_xu", "xu_cv")
    committed = False
    # noise model on human-resolved (deferred) labels; also applied to bought labels if noise_cal
    if debias:
        eta_known = float(noise)
        if noise_mode == "miss":
            M_deb = 1.0 / (1.0 - eta_known)
        else:
            M_deb = (1.0 - eta_known) / (1.0 - 2.0 * eta_known)

    def noisy(Lb, idx_items, mask):
        """Apply the deferral-label noise model to the labels Lb of the items `idx_items` where mask."""
        if not binary:
            return Lb
        if eta_pool is not None:
            flip = mask & (rng.random(Lb.shape) < eta_pool[idx_items])
        elif noise > 0:
            flip = mask & (rng.random(Lb.shape) < noise)
            if noise_mode == "miss":               # agent misses a model error (reports it as correct)
                flip &= (Lb == 1)
        else:
            return Lb
        return np.where(flip, 1.0 - Lb, Lb)

    def buy(n, dlt, use_fs):
        """Buy n labelled items from the current distribution; certify (union e-process or LTT-FS)."""
        idx = rng.integers(0, N, size=(S, n))
        v = v_pool[idx]
        Lc = (rng.random(idx.shape) < L_pool[idx]).astype(float) if has_r else L_pool[idx]
        if noise_cal:
            Lc = noisy(Lc, idx, np.ones_like(v, dtype=bool))
        bins = cur["bins"][idx]
        if use_fs:
            return ltt_fs_threshold(v, Lc, eps, K, dlt, k0, binary), None
        e = EProc(S, K, dlt)
        e.update(Lc - eps, bins, np.ones_like(v, dtype=bool))
        return e.best(), e

    if method in ("ltt", "ltt_fs", "ac_warm"):
        n_cal = int(params["n_cal"])
        if method == "ltt_fs":
            k_cur, _ = buy(n_cal, delta, True)
        elif method == "ltt":
            k_cur, _ = buy(n_cal, delta, False)
        else:
            k_cur, ep = buy(n_cal, delta, False)       # warm start: keep the e-process and continue
        audits += n_cal
        committed = method in ("ltt", "ltt_fs")
    if dblf:
        n_coef = float(params["n_coef"])
        ep_j = 0; next_epoch = 0
    if method == "naive_rb":
        S_sum = np.zeros((S, K + 1)); Q_sum = np.zeros((S, K + 1))
    if method == "plugin":
        plug = np.zeros((S, K + 1))
    n0_etc = params.get("n0", 0)
    if method in ("naive_pt", "naive_fs"):
        # genuinely naive: level-delta pointwise empirical-Bernstein bound per grid point,
        # no union over the grid, no time-uniform correction, recomputed every block
        S_sum = np.zeros((S, K + 1)); Q_sum = np.zeros((S, K + 1))
    if dbl:
        # POOLED doubling-trick batch calibrator: epoch j covers [T1(2^j-1), T1(2^(j+1)-1)); at the
        # start of epoch j the pooled calibration sample is topped up to n*(T1 2^j, delta_j)
        # labels (Prop. 10), delta_j = delta/((j+1)(j+2)), and the threshold is re-certified
        # on the pooled sample at level delta_j (union e-process or LTT-FS) and held fixed.
        T1 = int(params.get("T1", 1000)); kap = params.get("kappa", 0.2); nm = params.get("nmult", 1.0)
        v_cal, L_cal = [], []; n_have = 0; epoch = 0; next_start = 0

    t0 = 0
    ph_i = 0
    for blk in range(nb):
        Bc = min(B, T - t0)
        # ---- phase switch (drift) ----
        while ph_i + 1 < len(ph_list) and t0 >= ph_start[ph_i + 1]:
            ph_i += 1
            cur = ph_list[ph_i]
            v_pool, L_pool, rhat_pool, N = cur["v"], cur["L"], cur["rhat"], cur["N"]
            phi_grid, unsafe_grid, R_grid, tau_star = cur["phi"], cur["unsafe"], cur["R"], cur["tau_star"]
            mean_m_le, mean_m_all = cur["mean_m_le"], cur["mean_m_all"]
            eta_pool = cur["eta"]
        # ---- fresh-label doubling epochs: buy and re-certify at each epoch start ----
        if dblf and t0 >= next_epoch:
            ep_j += 1
            ell = B * 2 ** ep_j
            n_j = min(ell, max(10, int(np.ceil(n_coef * ell ** (2.0 / 3.0)))))   # never more labels than rounds
            d_j = delta / (ep_j * (ep_j + 1))
            k_cur, _ = buy(n_j, d_j, base == "ltt_fs_dblf")
            audits += n_j
            if nu is not None and t0 >= nu: audits_post += n_j
            next_epoch += ell
            committed = True
        t_mid = t0 + 1
        idx = rng.integers(0, N, size=(S, Bc))
        v = v_pool[idx]
        Lb = (rng.random(idx.shape) < L_pool[idx]).astype(float) if has_r else L_pool[idx]
        rh = rhat_pool[idx]
        bins = cur["bins"][idx]
        tau = grid[k_cur][:, None]
        below = v <= tau
        exp_def = np.zeros_like(below)
        aud = np.zeros_like(below)
        etc_explore = method == "etc" and t0 < n0_etc
        # ---- observation model ----
        if method == "full":
            obs = np.ones_like(below); pi = np.ones_like(v); w = 1.0
        elif base in ("ac", "ac_fs", "ac_cv", "ac_warm", "ac_const", "plugin", "naive_rb", "ac_debias", "ac_debias_fs"):
            if mon:
                q = np.minimum(1.0, gamma * (t0 - clock + 1.0) ** (-1 / 3))[:, None]
            else:
                q = params["q"] if method == "ac_const" else min(1.0, gamma * t_mid ** (-1 / 3))
            aud = below & (rng.random(v.shape) < q)
            obs = (~below) | aud
            pi = np.where(below, q, 1.0); w = q
        elif trusted:                              # trusted audits of EVERY item at rate q (all paid)
            if mon:
                q = np.minimum(1.0, gamma * (t0 - clock + 1.0) ** (-1 / 3))[:, None]
            else:
                q = min(1.0, gamma * t_mid ** (-1 / 3))
            aud = rng.random(v.shape) < q
            obs = aud
            pi = np.full_like(v, 1.0) * q; w = q
        elif method == "ac_xu":                    # AC + Xu-style covariate-dependent audit policy
            q = min(1.0, gamma * t_mid ** (-1 / 3))
            mm = np.sqrt(np.clip(rh, 1e-4, 1) * np.clip(1 - rh, 0, 1))
            qv = np.clip(q * mm / mean_m_le[k_cur][:, None], FLOOR * q, 1.0)
            aud = below & (rng.random(v.shape) < qv)
            obs = (~below) | aud
            pi = np.where(below, qv, 1.0); w = FLOOR * q
        elif method == "ac_defer":                 # explore by deferring automatable items (cost 1 each)
            p = min(1.0, gamma * t_mid ** (-1 / 3))
            exp_def = below & (rng.random(v.shape) < p)
            obs = (~below) | exp_def
            pi = np.where(below, p, 1.0); w = p
        elif method in ("xu", "xu_cv"):            # decoupled labelling: label requests ignore the decision
            q = min(1.0, gamma * t_mid ** (-1 / 3))
            if method == "xu_cv":
                mm = np.sqrt(np.clip(rh, 1e-4, 1) * np.clip(1 - rh, 0, 1))
                qv = np.clip(q * mm / mean_m_all, FLOOR * q, 1.0); w = FLOOR * q
            else:
                qv = np.full_like(v, q); w = q
            query = rng.random(v.shape) < qv
            obs = query; pi = qv
            aud = query & below                    # only labels of automated items are charged
        elif method == "etc":
            if etc_explore:
                below = np.zeros_like(below)
                obs = np.ones_like(below); pi = np.ones_like(v); w = 1.0
            else:
                obs = np.zeros_like(below); pi = np.ones_like(v); w = 1.0
        elif method in ("ltt", "ltt_fs") or dblf:
            obs = np.zeros_like(below); pi = np.ones_like(v); w = 1.0
        elif method in ("naive_pt", "naive_fs"):     # same audits as AC
            q = min(1.0, gamma * t_mid ** (-1 / 3))
            aud = below & (rng.random(v.shape) < q)
            obs = (~below) | aud
            pi = np.where(below, q, 1.0); w = q
        elif dbl:                                      # POOLED doubling calibrator
            if t0 == next_start:                       # start of epoch `epoch`
                ell = T1 * 2 ** epoch
                d_j = delta / ((epoch + 1) * (epoch + 2))
                n_tgt = int(np.ceil(nm * n_star_prop(eps, c, ell, d_j, K, kap)))
                n_new = max(0, n_tgt - n_have)
                if n_new > 0:
                    idx_c = rng.integers(0, N, size=(S, n_new))
                    v_c = v_pool[idx_c]
                    L_c = (rng.random(idx_c.shape) < L_pool[idx_c]).astype(float) if has_r else L_pool[idx_c]
                    if noise_cal:
                        L_c = noisy(L_c, idx_c, np.ones_like(v_c, dtype=bool))
                    v_cal.append(v_c); L_cal.append(L_c); n_have += n_new
                    audits += n_new
                    if nu is not None and t0 >= nu: audits_post += n_new
                    if method == "ltt_dbl":
                        b_c = grid_bins(v_c, K)
                        for j0 in range(0, n_new, 500):   # chunked to bound memory
                            ep.update(L_c[:, j0:j0 + 500] - eps, b_c[:, j0:j0 + 500],
                                      np.ones_like(v_c[:, j0:j0 + 500], dtype=bool))
                if method == "ltt_dbl":
                    k_cur = ep.best_at(np.log(K / d_j))
                else:
                    k_cur = ltt_fs_threshold(np.concatenate(v_cal, 1), np.concatenate(L_cal, 1),
                                             eps, K, d_j, k0, binary)
                tau = grid[k_cur][:, None]; below = v <= tau   # the new threshold applies from this block
                aud = np.zeros_like(below)
                epoch += 1; next_start += ell
            obs = np.zeros_like(below); pi = np.ones_like(v); w = 1.0
        else:
            raise ValueError(method)
        # label noise on deferred (human-resolved) items
        Lobs = noisy(Lb, idx, (~below) | exp_def)
        # ---- accounting (exact population quantities) ----
        k_eff = np.zeros(S, int) if etc_explore else k_cur
        tau_eff = grid[k_eff]
        short += Bc * np.maximum(cur["oracle_coverage"] - cur["coverage"][k_eff], 0.0)
        is_unsafe = unsafe_grid[k_eff]
        unsafe_any |= is_unsafe
        unsafe_rounds += Bc * is_unsafe
        exc = np.where(is_unsafe, R_grid[k_eff] - eps, 0.0)
        max_excess = np.maximum(max_excess, exc)
        n_aud = aud.sum(1)
        audits += n_aud
        if nu is not None and t0 >= nu:
            unsafe_post += Bc * is_unsafe
            excess_integral += Bc * exc
            last_unsafe_end = np.where(is_unsafe, t0 + Bc - nu, last_unsafe_end)
            positive_after = np.where(is_unsafe, False, positive_after | (k_eff > 0))
            max_excess_post = np.maximum(max_excess_post, exc)
            audits_post += n_aud
            delay = np.where(np.isnan(delay) & ~is_unsafe, t0 - nu, delay)
        explore += exp_def.sum(1)
        a_mask = below & ~exp_def
        auto += a_mask.sum(1)
        auto_err += (Lb * a_mask).sum(1)
        # ---- certification update ----
        if committed or (method == "etc" and not etc_explore):
            pass
        elif method == "plugin":
            zeta = np.where(obs, (Lobs - eps) / pi, 0.0)
            add = np.zeros((S, K + 2))
            np.add.at(add, (np.arange(S)[:, None].repeat(Bc, 1), bins), zeta)
            plug += np.cumsum(add, axis=1)[:, :K + 1]
            ok = plug <= 0; ok[:, 0] = True
            k_cur = K - np.argmax(ok[:, ::-1], axis=1)
        elif method == "naive_rb":
            # repeatedly recomputed FIXED-n empirical-Bernstein bound (no time-uniform correction)
            zeta = np.where(obs, w * (Lobs - eps) / pi, 0.0)
            a1 = np.zeros((S, K + 2)); a2 = np.zeros((S, K + 2))
            ii = np.arange(S)[:, None].repeat(Bc, 1)
            np.add.at(a1, (ii, bins), zeta); np.add.at(a2, (ii, bins), zeta ** 2)
            S_sum += np.cumsum(a1, 1)[:, :K + 1]; Q_sum += np.cumsum(a2, 1)[:, :K + 1]
            lg = np.log(2 * K / delta)
            ok = S_sum + np.sqrt(2 * Q_sum * lg) + 7 * lg / 3 <= 0; ok[:, 0] = True
            k_cur = K - np.argmax(ok[:, ::-1], axis=1)
        elif method in ("naive_pt", "naive_fs"):
            zeta = np.where(obs, w * (Lobs - eps) / pi, 0.0)
            a1 = np.zeros((S, K + 2)); a2 = np.zeros((S, K + 2))
            ii = np.arange(S)[:, None].repeat(Bc, 1)
            np.add.at(a1, (ii, bins), zeta); np.add.at(a2, (ii, bins), zeta ** 2)
            S_sum += np.cumsum(a1, 1)[:, :K + 1]; Q_sum += np.cumsum(a2, 1)[:, :K + 1]
            ok = naive_ok(S_sum, Q_sum, np.log(2.0 / delta))   # level delta, no union
            if method == "naive_pt":                           # largest tau with UCB <= eps
                k_cur = K - np.argmax(ok[:, ::-1], axis=1)
            else:                                              # fixed sequence from k0, stop at first failure
                rej = ok[:, k0:]
                first_fail = np.argmin(rej, axis=1)
                last = np.where(rej.all(1), K, k0 + first_fail - 1)
                k_cur = np.where(last >= k0, last, 0)
        elif dbl or dblf:                              # batch calibrators: threshold fixed within an epoch
            pass
        else:
            if cv:
                cvterm = (rh - eps) + np.where(obs, (Lobs - rh) / pi, 0.0)
                zeta = 0.5 * w * cvterm
                ep.update(zeta, bins, np.ones_like(below))
                upd_mask = np.ones_like(below)
            elif trusted:
                # predictable predictor: free (noisy) human label on deferred items, rhat otherwise;
                # trusted audit label Lb (clean) enters only through the IPW term
                g = np.where(below, rh, Lobs)
                cvterm = (g - eps) + np.where(obs, (Lb - g) / pi, 0.0)
                zeta = 0.5 * w * cvterm
                upd_mask = np.ones_like(below)
                ep.update(zeta, bins, upd_mask)
            elif debias:
                if noise_mode == "miss":
                    Lt = Lobs / (1.0 - eta_known)
                else:
                    Lt = (Lobs - eta_known) / (1.0 - 2.0 * eta_known)
                Lt = np.where(below, Lobs, Lt)         # audited labels are clean: no correction
                zeta = np.where(obs, w * (Lt - eps) / pi, 0.0) / M_deb
                upd_mask = obs
                ep.update(zeta, bins, upd_mask)
            else:
                zeta = np.where(obs, w * (Lobs - eps) / pi, 0.0)
                upd_mask = obs
                ep.update(zeta, bins, upd_mask)
            if mon:
                det.update(-zeta, bins, upd_mask)
                alarm = det.raw[np.arange(S), k_cur] & (k_cur > 0)
                if alarm.any():
                    if nu is not None and t0 + Bc >= nu:
                        alarm_delay = np.where(alarm & np.isnan(alarm_delay), t0 + Bc - nu, alarm_delay)
                    ep.reset(alarm); det.reset(alarm)
                    clock[alarm] = t0 + Bc
                    resets += alarm
            k_cur = ep.best()
        if record:
            traj.append((t0 + Bc, grid[k_cur].copy()))
        t0 += Bc
    cost = short + c * audits + explore
    out = dict(method=label, T=T, eps=eps, c=c, K=K, short=short, audits=audits,
               explore=explore, auto=auto / T, unsafe_any=unsafe_any,
               unsafe_frac=unsafe_rounds / T, max_excess=max_excess, cost=cost,
               realised=np.where(auto > 0, auto_err / np.maximum(auto, 1), 0.0), tau_star=tau_star)
    if nu is not None:
        out.update(nu=nu, unsafe_post=unsafe_post / (T - nu), max_excess_post=max_excess_post,
                   audits_post=audits_post, delay=np.where(np.isnan(delay), T - nu, delay),
                   recovered=~np.isnan(delay), tau_star_pre=ph_list[0]["tau_star"],
                   first_safe_delay=np.where(np.isnan(delay), T-nu, delay),
                   alarm_delay=np.where(np.isnan(alarm_delay), T-nu, alarm_delay),
                   alarm_censored=np.isnan(alarm_delay), recovery_delay=last_unsafe_end,
                   recovery_censored=last_unsafe_end >= T-nu,
                   positive_automation_resumed=positive_after, excess_risk_integral=excess_integral,
                   audit_cost=c*audits, unsafe_duration=unsafe_post)
    if mon:
        out["resets"] = resets
    if record:
        out["traj"] = traj
    return out


# =============================================================================
# Additive extension (later extension): "AC2" -- the same audit protocol as AC
# with three independent changes to the certificate / schedule.  Existing code
# above is untouched; new method names are "ac2" (union) and "ac2_fs".
#
#  (W) weight mode  wmode in {"q", "one", "mix"}
#        "q"   : the original IPW-floor increments  zeta = q (L-eps) 1{V<=tau} O/pi
#                (deferral labels enter at weight q)                [thm:safety]
#        "one" : every OBSERVED label enters at face value, zeta = (L-eps) 1{V<=tau} O
#                i.e. predictable weights omega_s(v) = q_s on the automated region
#                [0,tau_s] and omega_s(v) = 1 on the deferred region (tau_s, 1].
#                Validity: E[zeta | past] = Phi(tau) - (1-q_s) Phi(min(tau,tau_s)).
#                For unsafe tau <= tau_s this is q_s Phi(tau) >= 0; for tau > tau_s
#                it is >= Phi(tau) while the operated tau_s is safe.
#                Only the proof stops at sigma-1, before the first unsafe operation.
#                The deployed code never uses population truth to stop certification.
#                A first unsafe operation requires an earlier erroneous certificate,
#                allowing Ville plus union (or the fixed-sequence argument).
#        "mix" : W = (W^{q} + W^{one}) / 2 (stopped supermartingales in the proof).
#  (B) betting mode  bet in {"mix", "prpl", "hedge"}
#        "mix"  : the dyadic mixture Lambda = {2^-1..2^-J}            (as in AC)
#        "prpl" : one predictable plug-in bet per grid point,
#                 lambda_t(tau) = clip( -S1/(S2 + n0 eps), 0, lam_max ),
#                 S1 = sum of past increments at tau, S2 = sum of their squares
#                 (Waudby-Smith & Ramdas 2024, "predictable plug-in"); lambda_t is
#                 F_{t-1}-measurable (updated at block ends) and zeta <= 1, so each
#                 factor 1 - lambda_t zeta_t is non-negative with conditional mean
#                 <= 1 under H0: a test supermartingale, no mixture penalty.
#        "hedge": W = (W^{prpl} + W^{mix}) / 2.
#  (S) audit schedule  sched in {"fixed", "kappa", "double"}  (all predictable)
#        "fixed" : q_t = min{1, gamma t^{-1/3}}
#        "kappa" : gamma_t = mult * gamma_H(kappa_hat_t), kappa_hat_t the slope of the
#                  IPW plug-in curve Phi_hat near its zero crossing (clipped), from
#                  data up to the previous block.
#        "double": gamma doubles / halves at the end of geometric epochs
#                  [t1 2^e, t1 2^{e+1}) according to the ratio of the (plug-in
#                  estimated) shortfall to the audit spend of the epoch; at the
#                  optimum of a gamma^{-1/2} + b gamma the ratio is 2.
# Safety never depends on the schedule, the bets or the weights beyond the
# conditions stated above (predictability, zeta <= 1, omega non-decreasing in v with
# its only jump at tau_s), so Theorems 1 and 2 cover every combination.
# =============================================================================

def gamma_growth(eps, c, kappa, ell):
    """Audit scale from the e-process's MEAN log-growth (first-order analysis, in place
    of the high-probability Freedman bound behind gamma*).  Per audited-equivalent
    label the log-growth of the optimal bet at a safe tau is Phi(tau)^2/(2 eps), so tau
    is certified once A_t Phi^2/(2 eps) >= ell, i.e. at gap rho_t = sqrt(2 eps ell/A_t)
    / kappa.  With A_t = 1.5 gamma t^{2/3}: shortfall ~ (1/kappa) sqrt(3 eps ell)
    gamma^{-1/2} T^{2/3}, audits ~ 1.5 c gamma T^{2/3} (f-bar = 1).  Minimiser:
        gamma_H = ( sqrt(ell eps / 3) / (c kappa) )^{2/3}.
    ell = log(1/delta) for the fixed-sequence certificate, log(K/delta) for the union."""
    return (np.sqrt(ell * eps / 3.0) / (c * kappa)) ** (2.0 / 3.0)


class EProc2:
    """Per-grid-point e-processes with weight modes (W) and betting modes (B)."""

    def __init__(self, S, K, delta, eps, fs_k0=None, bet="hedge", wmode="mix", J=J_FIX,
                 n0=100.0, lam_max=0.5):
        self.S, self.K, self.eps = S, K, eps
        self.fs_k0 = fs_k0
        self.thresh = np.log(1.0 / delta) if fs_k0 is not None else np.log(K / delta)
        self.wmodes = ["q", "one"] if wmode == "mix" else [wmode]
        self.nw = len(self.wmodes)
        self.use_mix = bet in ("mix", "hedge")
        self.use_p = bet in ("prpl", "hedge")
        self.nb = int(self.use_mix) + int(self.use_p)
        if self.use_mix:
            self.lam = lambdas(J); self.L = len(self.lam)
            self.logw_m = np.zeros((S, K + 1, self.nw, self.L))
        if self.use_p:
            self.logw_p = np.zeros((S, K + 1, self.nw))
            self.s1 = np.zeros((S, K + 1, self.nw)); self.s2 = np.zeros((S, K + 1, self.nw))
            self.lam_p = np.zeros((S, K + 1, self.nw))       # predictable: set at block ends
            self.n0, self.lam_max = n0, lam_max
        self.raw = np.zeros((S, K + 1), dtype=bool)

    def _cum(self, s_idx, b, vals):
        """sum of vals over observed items with bin <= k, per (stream, k)."""
        S, K = self.S, self.K
        add = np.bincount((s_idx * (K + 1) + b), weights=vals, minlength=S * (K + 1))
        return np.cumsum(add.reshape(S, K + 1), axis=1)

    def update(self, zs, bins, mask, tcode=None, tval=None):
        """zs: list (one per weight mode) of (S,B) increments; bins, mask: (S,B).
        tcode (S,B) int / tval (S, ntypes, nw): discrete increment values (binary or
        few-valued losses), enabling an exact O(S K ntypes) plug-in update; if None the
        plug-in update is computed densely, O(S B K)."""
        S, K, L = self.S, self.K, getattr(self, "L", 0)
        if not mask.any():
            return
        s_idx = np.broadcast_to(np.arange(S)[:, None], mask.shape)[mask]
        b = bins[mask]
        if self.use_mix:
            for j, z in enumerate(zs):
                zz = z[mask]
                contrib = np.log1p(-np.outer(zz, self.lam))
                flat = (s_idx * (K + 1) + b)[:, None] * L + np.arange(L)[None, :]
                add = np.bincount(flat.ravel(), weights=contrib.ravel(), minlength=S * (K + 1) * L)
                self.logw_m[:, :, j, :] += np.cumsum(add.reshape(S, K + 1, L), axis=1)
        if self.use_p:
            for j, z in enumerate(zs):
                zz = z[mask]
                lam = self.lam_p[:, :, j]                                  # (S, K+1), predictable
                if tcode is not None:
                    nt = tval.shape[1]
                    tc = tcode[mask]
                    cnt = np.bincount((s_idx * (K + 1) + b) * nt + tc, minlength=S * (K + 1) * nt)
                    cnt = np.cumsum(cnt.reshape(S, K + 1, nt), axis=1)   # (S, K+1, nt)
                    lv = np.log1p(-lam[:, :, None] * tval[:, None, :, j])  # (S, K+1, nt)
                    self.logw_p[:, :, j] += (cnt * lv).sum(axis=2)
                else:
                    kk = np.arange(K + 1)
                    inc = (mask[:, :, None] & (bins[:, :, None] <= kk[None, None, :]))
                    dense = np.log1p(-lam[:, None, :] * z[:, :, None]) * inc
                    self.logw_p[:, :, j] += dense.sum(axis=1)
                # running moments for the next block's bet
                self.s1[:, :, j] += self._cum(s_idx, b, zz)
                self.s2[:, :, j] += self._cum(s_idx, b, zz ** 2)
            self.lam_p = np.clip(-self.s1 / (self.s2 + self.n0 * self.eps), 0.0, self.lam_max)
        # combine: uniform prior over betting modes and weight modes
        parts = []
        if self.use_mix:
            m = self.logw_m.max(axis=3)
            parts.append(m + np.log(np.exp(self.logw_m - m[..., None]).sum(axis=3)) - np.log(L))
        if self.use_p:
            parts.append(self.logw_p)
        comb = np.stack(parts, axis=3)                                  # (S, K+1, nw, nb)
        comb = comb.reshape(S, K + 1, -1)
        mm = comb.max(axis=2)
        mix = mm + np.log(np.exp(comb - mm[..., None]).sum(axis=2)) - np.log(comb.shape[2])
        self.raw |= mix >= self.thresh                                  # permanent (Ville)

    def best(self):
        K = self.K
        if self.fs_k0 is None:
            cert = self.raw.copy(); cert[:, 0] = True
            return K - np.argmax(cert[:, ::-1], axis=1)
        ok = self.raw[:, self.fs_k0:]
        allok = ok.all(1)
        first_fail = np.argmin(ok, axis=1)
        last = np.where(allok, K, self.fs_k0 + first_fail - 1)
        return np.where(last >= self.fs_k0, last, 0)


def run2(pop, eps, T, S, method, c=1.0, K=200, delta=0.05, seed=0, params=None,
         Phi=None, tau_star=None, record=False, noise=0.0, noise_mode="sym", B=B_FIX):
    """AC2 driver: same stream generation, accounting and output format as `run`
    (identical seeds give identical item/label draws), for methods "ac2" / "ac2_fs".
    params: gamma, wmode, bet, sched, mult, ell, kap_lo, kap_hi, rho, t_min, t1, n0, lam_max, k0."""
    assert method in ("ac2", "ac2_fs")
    params = params or {}
    rng = np.random.default_rng(seed)
    v_pool = pop["v"]
    has_r = "r" in pop
    L_pool = pop["r"] if has_r else pop["L"]
    N = len(v_pool)
    grid = np.arange(K + 1) / K
    bins_pool = grid_bins(v_pool, K)
    sorted_v = np.sort(v_pool)
    F_grid = np.searchsorted(sorted_v, grid, side="right") / N
    oracle_coverage = float(np.searchsorted(sorted_v, tau_star, side="right") / N)
    phi_grid = Phi(grid)
    unsafe_grid = phi_grid > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        R_grid = np.where(F_grid > 0, eps + phi_grid / np.maximum(F_grid, 1e-12), 0.0)
    nb = int(np.ceil(T / B))
    k0 = params.get("k0", K // 4)
    fs = method == "ac2_fs"
    ep = EProc2(S, K, delta, eps, fs_k0=k0 if fs else None, bet=params.get("bet", "hedge"),
                wmode=params.get("wmode", "mix"), n0=params.get("n0", 100.0),
                lam_max=params.get("lam_max", 0.5))
    # discrete loss values -> exact grouped plug-in update
    lvals = np.array([0.0, 1.0]) if has_r else np.unique(pop["L"])
    if len(lvals) > 8:
        lvals = None
    sched = params.get("sched", "fixed")
    mult = params.get("mult", 1.0)
    gam = np.full(S, float(params.get("gamma", 1.0)))
    ell = params.get("ell", np.log(1 / delta) if fs else np.log(K / delta))
    kap_lo, kap_hi, rho = params.get("kap_lo", 0.05), params.get("kap_hi", 1.0), params.get("rho", 0.05)
    t_min = params.get("t_min", 1000)
    t1 = params.get("t1", 1000)
    g_lo, g_hi = gam[0] / 16.0, gam[0] * 16.0
    plug = np.zeros((S, K + 1))                      # IPW plug-in curve t * Phi_hat(tau_k)
    ep_end = t1; ep_aud = np.zeros(S); ep_tau = np.zeros(S); ep_len = 0
    k_cur = np.zeros(S, dtype=int)
    short = np.zeros(S); audits = np.zeros(S); explore = np.zeros(S)
    auto = np.zeros(S); auto_err = np.zeros(S)
    unsafe_any = np.zeros(S, dtype=bool); unsafe_rounds = np.zeros(S); max_excess = np.zeros(S)
    gam_path = []
    traj = []
    t0 = 0
    for blk in range(nb):
        Bc = min(B, T - t0)
        t_mid = t0 + 1
        idx = rng.integers(0, N, size=(S, Bc))
        v = v_pool[idx]
        Lb = (rng.random(idx.shape) < L_pool[idx]).astype(float) if has_r else L_pool[idx]
        bins = bins_pool[idx]
        tau = grid[k_cur][:, None]
        below = v <= tau
        qv = np.minimum(1.0, gam * t_mid ** (-1 / 3))
        q = qv[:, None]
        aud = below & (rng.random(v.shape) < q)
        obs = (~below) | aud
        pi = np.where(below, q, 1.0)
        Lobs = Lb
        if noise > 0 and lvals is not None and len(lvals) == 2:
            flip = (~below) & (rng.random(v.shape) < noise)
            if noise_mode == "miss":
                flip &= (Lb == 1)
            Lobs = np.where(flip, 1.0 - Lb, Lb)
        # ---- accounting (exact population quantities) ----
        tau_eff = grid[k_cur]
        short += Bc * np.maximum(oracle_coverage - F_grid[k_cur], 0.0)
        is_unsafe = unsafe_grid[k_cur]
        unsafe_any |= is_unsafe
        unsafe_rounds += Bc * is_unsafe
        max_excess = np.maximum(max_excess, np.where(is_unsafe, R_grid[k_cur] - eps, 0.0))
        audits += aud.sum(1)
        auto += below.sum(1)
        auto_err += (Lb * below).sum(1)
        # ---- certification update ----
        base = np.where(obs, Lobs - eps, 0.0)
        zs = []
        for wm in ep.wmodes:
            zs.append(np.where(below, base, q * base) if wm == "q" else base)
        tcode = tval = None
        if lvals is not None:
            li = np.searchsorted(lvals, Lobs)
            nl = len(lvals)
            tcode = (~below).astype(int) * nl + li                     # audited types first
            tval = np.zeros((S, 2 * nl, ep.nw))
            for j, wm in enumerate(ep.wmodes):
                tval[:, :nl, j] = (lvals - eps)[None, :]
                tval[:, nl:, j] = (lvals - eps)[None, :] * (qv[:, None] if wm == "q" else 1.0)
        ep.update(zs, bins, obs, tcode, tval)
        k_cur = ep.best()
        # ---- plug-in curve and data-driven schedules (predictable: used next block) ----
        if sched != "fixed":
            zi = np.where(obs, (Lobs - eps) / pi, 0.0)
            add = np.zeros((S, K + 2))
            np.add.at(add, (np.arange(S)[:, None].repeat(Bc, 1), bins), zi)
            plug += np.cumsum(add, axis=1)[:, :K + 1]
            t_now = t0 + Bc
            okp = plug <= 0; okp[:, 0] = True
            k_hat = K - np.argmax(okp[:, ::-1], axis=1)              # plug-in tau*
            if sched == "kappa" and t_now >= t_min:
                kk = k_hat - int(round(rho * K))
                slope = np.where(kk >= 1, -plug[np.arange(S), np.maximum(kk, 0)] / (t_now * rho), kap_hi)
                kap = np.clip(slope, kap_lo, kap_hi)
                gam = mult * gamma_growth(eps, c, kap, ell)
            elif sched == "double":
                ep_aud += aud.sum(1); ep_tau += Bc * tau_eff; ep_len += Bc
                if t_now >= ep_end:
                    s_hat = np.maximum(ep_len * grid[k_hat] - ep_tau, 0.0)
                    ratio = s_hat / np.maximum(c * ep_aud, 1e-9)
                    gam = np.where(ratio > 4.0, gam * 2.0, np.where(ratio < 1.0, gam / 2.0, gam))
                    gam = np.clip(gam, g_lo, g_hi)
                    ep_aud[:] = 0; ep_tau[:] = 0; ep_len = 0; ep_end *= 2
        if record:
            traj.append((t0 + Bc, grid[k_cur].copy()))
            gam_path.append(float(np.mean(gam)))
        t0 += Bc
    cost = short + c * audits + explore
    out = dict(method=method, T=T, eps=eps, c=c, K=K, short=short, audits=audits,
               explore=explore, auto=auto / T, unsafe_any=unsafe_any,
               unsafe_frac=unsafe_rounds / T, max_excess=max_excess, cost=cost,
               realised=np.where(auto > 0, auto_err / np.maximum(auto, 1), 0.0), tau_star=tau_star,
               gamma_final=gam.copy())
    if record:
        out["traj"] = traj; out["gamma_path"] = gam_path
    return out
