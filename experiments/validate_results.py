"""Require the complete declared experiment inventory before rendering any results.

Blank legacy table cells mean a method was not scheduled in that protocol; an
absent scheduled row, duplicate row, nonfinite metric, or broken cost identity
is an error. Counts derive from the prespecified driver grids, not old outputs.

The experiments E1 to E3 live in dated folders under results/. Their check compares
every file with manifest.json, the records with the frozen design, and summary.json with a
recomputation from the records.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import run_experiments as RE
import run_adaptive as RA

IDENTITY='pop eps T method variant c K protocol delta gmult noise noise_mode noise_item noise_cal drift lower_risk q'.split()
def expected_counts():
    s=len(RE.SIM);r=len(RE.REAL);a=len(RE.ALL);u=len(RE.TUNABLE);n=len(RE.NOISE_CELLS)
    counts=dict(main=s*3*(a+2*u),real=r*(4*a+u),rates=3*5*5,cost=5*7,grid=3*2*3,lb=2*3,
        horizon=4*5*6,delta=2*(s+1)*2*5,noise=3*n*2,delta_naive=2*(s+1)*2*4,
        real_naive=r*3*2,horizon_dbl=4*5*4,real_dbl=r*4,main_tuned=s*3*2*u,real_tuned=r*u,
        noise2=3*(n*(2*len(RE.NOISE_METHODS)+3)+2),noise_civil=17,
        adaptive=len(RA.CELLS)*(len(RA.BASE)+len(RA.VARIANTS)),adaptive_P2=len(RA.CELLS)*len(RA.P2_METHODS),
        adaptive_delta=2*(s+1)*2*2,adaptive_horizon=5*2)
    return counts

def validate_rows(name,rows,count):
    if not isinstance(rows,list) or len(rows)!=count:
        raise ValueError(f'{name}: expected {count} scheduled cells, got {len(rows)}')
    seen=set();streams=0
    for i,r in enumerate(rows):
        key=json.dumps({k:r[k] for k in IDENTITY if k in r},sort_keys=True)
        if key in seen:raise ValueError(f'{name}: duplicate scheduled cell {key}')
        seen.add(key);size=len(r['cost']);streams+=size
        if size!=r.get('streams',r.get('S',size)):raise ValueError(f'{name}/{i}: stream count mismatch')
        for k in ['cost','short','audits','unsafe_any']:
            x=np.asarray(r[k],float)
            if x.shape!=(size,) or not np.isfinite(x).all() or (x < -1e-9).any():
                raise ValueError(f'{name}/{i}: invalid {k}')
        if not np.isin(r['unsafe_any'],[0,1]).all():raise ValueError(f'{name}/{i}: nonbinary unsafe flag')
        expected=np.asarray(r['short'])+r['c']*np.asarray(r['audits'])+np.asarray(r.get('explore',0))
        if not np.allclose(r['cost'],expected,rtol=0,atol=1e-6):raise ValueError(f'{name}/{i}: cost identity failed')
    return dict(cells=len(rows),streams=streams)

def validate(directory):
    root=Path(directory);report={}
    for name,count in expected_counts().items():
        p=root/f'{name}.json'
        if not p.exists():raise FileNotFoundError(f'Required reproduction input missing: {p}')
        report[name]=validate_rows(name,json.loads(p.read_text()),count)
    for name,keys in [('lb_traj',{'lb+','lb-'}),('adaptive_P2_tuning',{'tuned','pilot_cost'})]:
        data=json.loads((root/f'{name}.json').read_text())
        if not keys<=data.keys():raise ValueError(f'{name}: incomplete required input')
    (root/'result_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
# ---------------------------------------------------------------- experiments E1, E2, E3

STUDIES={'E1':'e1-slopes-20261210','E2':'e2-batchrule-20261210','E3':'e3-horizon-20261212'}
RUN_FIELDS=('created_utc','git','code_commit','freeze_sha256','gate')     # facts of the run, not of the records

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check_manifest(folder):
    """manifest.json lists every file with its SHA-256 and size. Only Markdown notes may be absent."""
    folder=Path(folder);listed=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))['files']
    present={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}-{'manifest.json'}
    if present-set(listed):raise ValueError(f'{folder.name}: files not in manifest.json: {sorted(present-set(listed))}')
    absent=sorted(set(listed)-present)
    if any(not name.endswith('.md') for name in absent):raise ValueError(f'{folder.name}: missing files: {absent}')
    for name in sorted(present):
        if sha(folder/name)!=listed[name]['sha256'] or (folder/name).stat().st_size!=listed[name]['bytes']:
            raise ValueError(f'{folder.name}: {name} differs from manifest.json')
    return dict(files=len(present),absent_notes=absent)

def check_streams(where,fields,size,cost):
    """Every per-stream list is complete, finite and nonnegative, and the cost identity holds."""
    x={k:np.asarray(v,float) for k,v in fields.items()}
    for k,v in x.items():
        if v.shape!=(size,) or not np.isfinite(v).all() or (v < -1e-9).any():raise ValueError(f'{where}: invalid {k}')
    if not np.isin(x['unsafe'],[0,1]).all():raise ValueError(f'{where}: nonbinary unsafe flag')
    if not np.allclose(x['cost'],cost(x),rtol=0,atol=1e-6):raise ValueError(f'{where}: cost identity failed')

def same(a,b,where='',rtol=1e-9,atol=1e-12):
    """Raise unless both have the same structure and values, floats within the tolerance."""
    if isinstance(a,dict) and isinstance(b,dict):
        if a.keys()!=b.keys():raise ValueError(f'{where}: different keys')
        for k in a:same(a[k],b[k],f'{where}/{k}',rtol,atol)
    elif isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):raise ValueError(f'{where}: different lengths')
        for i,(u,v) in enumerate(zip(a,b)):same(u,v,f'{where}/{i}',rtol,atol)
    elif type(a) is float or type(b) is float:
        if a is None or b is None or not np.isclose(a,b,rtol=rtol,atol=atol):raise ValueError(f'{where}: {a} against {b}')
    elif a!=b:raise ValueError(f'{where}: {a!r} against {b!r}')

def raw_files(folder,names):
    got={p.name for p in (folder/'raw').iterdir()}
    if got!=set(names):raise ValueError(f'{folder}: raw records differ from the design: {sorted(got^set(names))}')

def compare_summary(folder,new,extra=()):
    old=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    same({k:v for k,v in old.items() if k not in RUN_FIELDS},json.loads(json.dumps(new)),f'{folder.name}/summary.json')
    if old['freeze_sha256']!=sha(folder/'freeze.json'):raise ValueError(f'{folder.name}: summary.json is not from freeze.json')
    macros=json.loads((folder/'paper_macros.json').read_text(encoding='utf-8'))
    if macros['summary_sha256']!=sha(folder/'summary.json'):raise ValueError(f'{folder.name}: paper_macros.json is out of date')

def validate_e2(folder):
    """Raw records against the frozen design, then summary.json recomputed from them."""
    import run_e2 as R2
    fz=R2.read_json(folder/'freeze.json');streams=0
    if fz['pilot_summary_sha256']!=sha(folder/'pilot'/'pilot_summary.json'):raise ValueError('E2: pilot summary changed')
    for base,cells in [(folder/'pilot',R2.PILOT),(folder,R2.EVAL)]:
        raw_files(base,[f'cell-{j}.json' for j in cells]);raw=R2.load_raw(base,cells)
        for j,rec in raw.items():
            if (rec['pool'],rec['eps'],rec['c'])!=tuple(R2.CELLS[j]) or rec['config']!=fz['config']:
                raise ValueError(f'E2 cell {j}: not the frozen design')
            pilot={key:m for key,_,m in R2.method_keys()}
            if set(rec['methods'])!=set(pilot):raise ValueError(f'E2 cell {j}: method inventory')
            for m,d in rec['methods'].items():
                check_streams(f'E2 cell {j} {m}',{k:d[k] for k in ('cost','short','audit','pilot','n','k','unsafe')},R2.S_DEF,
                              lambda x:x['short']+rec['c']*(x['n']+pilot[m]))
                streams+=R2.S_DEF
    compare_summary(folder,R2.summarize(raw,fz['m_star']))
    return dict(cells=len(R2.EVAL),pilot_cells=len(R2.PILOT),streams=streams)

def validate_e3(folder):
    import run_e3 as R3
    fz=R3.R2.read_json(folder/'freeze.json');streams=0
    if fz['engine_check_sha256']!=sha(folder/'pilot'/'engine_check.json'):raise ValueError('E3: engine check changed')
    for base,cells in [(folder/'pilot',R3.PILOT),(folder,R3.EVAL)]:
        jobs=R3.jobs_for(cells,R3.T_GRID);raw_files(base,[R3.job_name(x) for x in jobs])
        data,batch=R3.load_raw(base,cells)
        for job in jobs:
            rec=R3.R2.read_json(base/'raw'/R3.job_name(job));j=job[1]
            if (rec['pool'],rec['eps'],rec['c'])!=tuple(R3.CELLS[j]) or rec['config']!=fz['config']:
                raise ValueError(f'E3 {R3.job_name(job)}: not the frozen design')
        for j in cells:
            if set(batch[j]['methods'])!=set(R3.BATCH):raise ValueError(f'E3 cell {j}: method inventory')
            for m in R3.METHODS:
                for T in R3.T_GRID:
                    check_streams(f'E3 cell {j} {m} T={T}',data[j][m][T],R3.S_DEF,
                                  lambda x:x['short']+batch[j]['c']*x['labels']+x.get('explore',0))
                    streams+=R3.S_DEF
    same(R3.R2.read_json(folder/'gate.json'),json.loads(json.dumps(R3.gate(data,R3.EVAL))),'E3 gate.json')
    compare_summary(folder,R3.summarize(data,R3.EVAL))
    return dict(cells=len(R3.EVAL),pilot_cells=len(R3.PILOT),streams=streams)

def validate_e1(folder):
    """No run of its own: the slopes must follow from the archived per-stream costs."""
    import e1_slopes as E1
    sources=E1.check_sources();_,diff=E1.check_reproduction(E1.load_json('results/rates.json'),E1.load_json('results/slopes.json'))
    sm=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    if {k:v['sha256'] for k,v in sm['sources'].items()}!=sources:raise ValueError('E1: summary.json has other sources')
    return dict(max_abs_diff=diff)

def validate_studies(directory):
    """Manifests, records and summaries of E1 to E3. Writes nothing."""
    out={}
    for name,check in [('E1',validate_e1),('E2',validate_e2),('E3',validate_e3)]:
        folder=Path(directory)/STUDIES[name]
        out[name]=dict(check_manifest(folder),**check(folder))
    return out

if __name__=='__main__':
    print(json.dumps(validate(RE.OUT),indent=2))
    print(json.dumps(validate_studies(Path(__file__).resolve().parents[1]/'results'),indent=2))
