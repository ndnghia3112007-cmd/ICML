"""Diagnostics: matched fixed-n tests and exact finite-pool oracles.
Run: python experiments/matched_tests.py (from paper/).
No tuning: budgets 5k/20k, K=200, J=20, k0=50, delta=.05, T=1e5,
c=.3, 200 shared iid calibration samples per cell. Evaluates CURRENT wealth
at fixed n, not an optional-stopping or permanent-crossing batch certificate.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta
import populations as P
import engine as E
import run_experiments as RE

OUT = Path(RE.OUT) / 'matched_tests'

def stats(a):
    a = np.asarray(a, dtype=float)
    return dict(mean=float(a.mean()), half95=float(1.96*a.std(ddof=1)/np.sqrt(len(a))))

def binstats(a):
    k, n = int(np.sum(a)), len(a)
    return dict(count=k, n=n, interval95=[float(beta.ppf(.025,k,n-k+1)) if k else 0.,
                                        float(beta.ppf(.975,k+1,n-k)) if k<n else 1.])

def logwealth(v, losses, eps, K=200):
    # Direct sufficient-statistic calculation, checked against EProc below.
    values, inv = np.unique(losses, return_inverse=True)
    counts = np.zeros((K+1,len(values)), dtype=int)
    np.add.at(counts, (E.grid_bins(v,K), inv), 1)
    lw = np.cumsum(counts,axis=0) @ np.log1p(-(values[:,None]-eps)*E.lambdas())
    return logsumexp(lw,axis=1)-np.log(E.J_FIX)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    K, k0, S, T, c, delta = 200, 50, 200, 100000, .3, .05
    # Independent small-sample agreement, including nonbinary losses and ties.
    v=np.array([.1,.2,.2,.9]); loss=np.array([0.,.3,1.,.7])
    ep=E.EProc(1,K,delta)
    ep.update((loss-.05)[None,:], E.grid_bins(v,K)[None,:], np.ones((1,4),bool))
    assert np.allclose(logwealth(v,loss,.05), logsumexp(ep.logw[0],axis=1)-np.log(E.J_FIX),atol=1e-12)
    atomic_phi,atomic_ts=P.truth(dict(v=np.array([.5]),L=np.array([1.])),.2)
    assert atomic_ts==0 and atomic_phi(.5)>0
    cells=[('router',.03),('router',.05),('workflow',.05)]
    records=[]; summaries=[]; contrasts=[]
    for cell,(name,eps) in enumerate(cells):
        pop=RE.pop(name,eps); phi,ts=P.truth(pop,eps)
        vs=np.sort(pop['v']); F=np.searchsorted(vs,np.arange(K+1)/K,side='right')/len(vs)
        oracle=np.searchsorted(vs,ts,side='right')/len(vs)
        for rep in range(S):
            rng=np.random.default_rng(20261122+100000*cell+rep)
            idx=rng.integers(len(vs),size=20000)
            for n in (5000,20000):
                mix=logwealth(pop['v'][idx[:n]],pop['L'][idx[:n]],eps,K)
                gate=mix>=np.log(1/delta)
                failures=np.flatnonzero(~gate[k0:]); blocked=int(k0+failures[0]) if len(failures) else K+1
                fs=max(0,blocked-1) if blocked>k0 else 0
                union=np.flatnonzero(mix[1:]>=np.log(K/delta))+1
                ku=int(union[-1]) if len(union) else 0
                for method,k in [('union',ku),('FS',fs)]:
                    short=T*max(oracle-F[k],0.)
                    records.append(dict(pop=name,eps=eps,rep=rep,n=n,method=method,k=k,
                        first_gate_rejected=bool(gate[k0]),first_blocked_index=blocked,
                        coverage=float(F[k]),oracle_coverage=float(oracle),
                        unsafe=bool(phi(k/K)>1e-12),shortfall=short,paid_labels=n,
                        exploration=0,audit_cost=c*n,cost=short+c*n))
        for n in (5000,20000):
            for method in ('union','FS'):
                rr=[r for r in records if r['pop']==name and r['eps']==eps and r['n']==n and r['method']==method]
                summaries.append(dict(pop=name,eps=eps,n=n,method=method,
                    normalized_cost=stats([100*r['cost']/T for r in rr]),
                    coverage=stats([100*r['coverage'] for r in rr]),
                    first_gate=binstats([r['first_gate_rejected'] for r in rr]),
                    unsafe=binstats([r['unsafe'] for r in rr]),
                    first_blocked_index=stats([r['first_blocked_index'] for r in rr])))
            ur=[r['cost'] for r in records if r['pop']==name and r['eps']==eps and r['n']==n and r['method']=='union']
            fr=[r['cost'] for r in records if r['pop']==name and r['eps']==eps and r['n']==n and r['method']=='FS']
            contrasts.append(dict(pop=name,eps=eps,n=n,FS_minus_union=stats(100*(np.array(fr)-ur)/T)))
    audits=[]
    for name,eps in [(f'{d}:{m}',.03) for d,m in RE.REAL]+cells:
        pop=RE.pop(name,eps); phi,ts=P.truth(pop,eps)
        v=pop['v']; losses=pop.get('r',pop['L']); order=np.argsort(v); sv=v[order]
        ends=np.r_[np.flatnonzero(np.diff(sv)!=0)+1,len(v)]
        excess=np.cumsum(losses[order]-eps)/len(v)
        feasible=ends[excess[ends-1]<=1e-12]
        best=int(feasible[-1]) if len(feasible) else 0
        stored=int(np.searchsorted(sv,ts,side='right')) if ts else 0
        assert stored==best and phi(ts)<=1e-12
        grid=np.arange(1,K+1)/K
        safe=grid[np.asarray(phi(grid))<=1e-12]
        gridcoverage=float(np.max(np.searchsorted(sv,safe,side='right')/len(v))) if len(safe) else 0.
        audits.append(dict(pop=name,eps=eps,n=len(v),prefix_coverage=best/len(v),stored_threshold=ts,
                           stored_coverage=stored/len(v),grid_coverage=gridcoverage))
    # Compare against the oracle actually retained in historical headline/run-family rows.
    audit_map={(a['pop'],a['eps']):a for a in audits}
    stored_checks=[]
    for path in sorted(Path(RE.OUT).glob('*.json')):
        if not path.stem.startswith(('real','main','adaptive','horizon','delta')): continue
        rows=json.loads(path.read_text())
        if not isinstance(rows,list): continue
        count=0
        for row in rows:
            if not isinstance(row,dict) or 'tau_star' not in row: continue
            a=audit_map.get((row.get('pop'),row.get('eps')))
            if a is None: continue
            assert abs(row['tau_star']-a['stored_threshold'])<1e-12,(path.name,row.get('method'))
            count+=1
        if count: stored_checks.append(dict(file=path.name,rows=count,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    # Oracle inputs may change evaluation but must not change deployed actions.
    pop=RE.pop('router',.05); phi,ts=P.truth(pop,.05)
    kw=dict(eps=.05,T=1000,S=4,method='ac2_fs',c=.3,K=200,delta=.05,seed=77,
            params=dict(gamma=2.,wmode='mix',bet='hedge'),record=True)
    a=E.run2(pop,Phi=phi,tau_star=ts,**kw)
    b=E.run2(pop,Phi=lambda x: np.ones_like(x,dtype=float),tau_star=0.,**kw)
    checked=[]
    for key in ('audits','explore','auto','gamma_final'):
        if key in a:
            assert np.array_equal(a[key],b[key]),key
            checked.append(key)
    assert len(a['traj'])==len(b['traj'])
    assert all(ta==tb and np.array_equal(ka,kb) for (ta,ka),(tb,kb) in zip(a['traj'],b['traj']))
    assert np.array_equal(a['gamma_path'],b['gamma_path'])
    checked.extend(['complete_block_threshold_trajectory','complete_audit_scale_trajectory'])
    payload=dict(protocol=dict(K=K,J=20,k0=k0,S=S,T=T,c=c,delta=delta,budgets=[5000,20000],
        base_seed=20261122,pointwise_test='fixed-n dyadic e-mixture',shared_calibration=True,
        budget_samples_nested=True,tuning='none; exploratory diagnostic'),
        summaries=summaries,paired_contrasts=contrasts,records=records,oracle_audit=audits,stored_oracle_checks=stored_checks,
        semantic_checks=dict(atom_supremum_counterexample=True,direct_wealth_matches_engine=True,oracle_independent_outputs=checked),
        burn_in_example=dict(eps=.1,kappa=.1,rho=.0625,lbar=35,
                             A=max(784*.1*35/(.1*.0625)**2,52*35/(.1*.0625)),T=100000))
    (OUT/'diagnostics.json').write_text(json.dumps(payload,indent=2)+'\n')
    lines=[]
    for r in summaries:
        nm='Router' if r['pop']=='router' else 'Workflow'; st=r['normalized_cost'];cv=r['coverage']
        lines.append(f"{nm} & {100*r['eps']:.0f} & {r['n']//1000}k & {r['method']} & {st['mean']:.2f} $\\pm$ {st['half95']:.2f} & {cv['mean']:.2f} & {r['first_gate']['count']}/200 & {r['unsafe']['count']}/200 \\\\")
    (OUT/'matched_batch_rows.tex').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:payload[k] for k in ('summaries','paired_contrasts','oracle_audit','semantic_checks','burn_in_example')},indent=2))

if __name__=='__main__': main()
