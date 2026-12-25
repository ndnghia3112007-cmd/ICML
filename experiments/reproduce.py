"""Explicit isolated reproduction pipeline; historical outputs are never inputs."""
import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
PAPER = Path(__file__).resolve().parents[1]
BLOCKS = 'main real rates cost grid lb horizon delta noise naive dbl tuned noise2 noise_civil'.split()
POOLS = ['banking77_tfidf','banking77_bge','clinc150_tfidf','clinc150_bge','civil_tfidf','civil_tox']
STAGES = ['experiments','adaptive','checks','figures','build']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def complete_metadata(m, out):
    """Store concrete per-cell configurations and seed records with the run."""
    keys='pop method variant protocol eps c T K J B S streams seed delta params mult gmult noise noise_mode noise_item noise_cal drift lower_risk q theta nu change_index delta_certificate delta_monitor episode_budget safe_prefix'.split()
    configs={}
    for p in sorted((out/'results').glob('*.json')):
        rows=json.loads(p.read_text())
        if isinstance(rows,list) and rows and isinstance(rows[0],dict) and 'cost' in rows[0]:
            configs[p.name]=[{k:r[k] for k in keys if k in r} for r in rows]
    m['configurations']=configs
    m['seeds']=sorted({r['seed'] for rows in configs.values() for r in rows if 'seed' in r}|{60000})
    m['seed_conventions']=dict(lower_bound_trajectory=60000,bootstrap=20261108,transfer_pilot='10000 + int(eps*1000) + int(c*10) + 31*grid_index; complete driver source hashed',population_inputs='Fixed NPZ hashes; synthetic generators and their fixed seeds in hashed populations.py')
    m['manuscript_sources']={str(p.relative_to(PAPER)):sha(p) for p in PAPER.rglob('*.tex') if p.parent==PAPER or p.parent==PAPER/'sections'}
    m['manuscript_sources']['refs.bib']=sha(PAPER/'refs.bib')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',type=Path,default=PAPER/'data')
    ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--clean',action='store_true',help='Require empty outputs; never delete old runs')
    ap.add_argument('--stages',nargs='+',choices=STAGES,default=STAGES)
    a=ap.parse_args(); out=(a.output_dir or PAPER/'reproductions'/dt.datetime.now().strftime('%Y%m%d-%H%M%S')).resolve()
    if a.clean and out.exists() and any(out.iterdir()): ap.error('--clean requires an empty/new directory')
    data=a.input_dir.resolve(); inputs={str(data/f'{n}.npz'):sha(data/f'{n}.npz') for n in POOLS}
    out.mkdir(parents=True,exist_ok=True)
    for d in ['results','figures','logs']: (out/d).mkdir(exist_ok=True)
    env=dict(os.environ,JEV_DATA_DIR=str(data),JEV_RESULTS_DIR=str(out/'results'),JEV_FIGURES_DIR=str(out/'figures'),JEV_RESUME_CACHE='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    def git(*args):
        if not (PAPER.parent/'.git').exists() and not (PAPER/'.git').exists():
            return 'no-git-history'
        return subprocess.check_output(['git',*args],cwd=PAPER).decode().strip()
    src=lambda:{str(p.relative_to(PAPER)):sha(p) for p in (PAPER/'experiments').iterdir() if p.suffix in ['.py','.cpp']}
    prior=[]
    if (out/'manifest.json').exists():
        previous=out/'logs'/('manifest-'+dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.json')
        shutil.copy2(out/'manifest.json',previous);prior=[str(previous.relative_to(out))]
    m=dict(prior_manifests=prior,started=dt.datetime.now(dt.timezone.utc).isoformat(),status='running',inputs=inputs,revision=git('rev-parse','HEAD'),diff_sha256=hashlib.sha256(git('diff','--binary').encode()).hexdigest(),sources=src(),python=sys.version,dependencies={k:importlib.metadata.version(k) for k in ['numpy','scipy','matplotlib']},stages=a.stages,commands=[],defaults=dict(streams=200,pilot_streams=40,K=200,J=20,B=100),output=str(out))
    m['workers']=int(env.get('JEV_PROCS',16))
    m['configuration_sha256']=hashlib.sha256(json.dumps(dict(stages=a.stages,defaults=m['defaults'],workers=m['workers']),sort_keys=True).encode()).hexdigest()
    tools=[('latexmk',['latexmk','-v'])]
    for name,cmd in tools:
        m[name]=subprocess.check_output(cmd,stderr=subprocess.STDOUT).decode().strip()
    def save(): (out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    def run(name,cmd,cwd=PAPER):
        e=dict(name=name,command=[str(x) for x in cmd],cwd=str(cwd),started=time.time(),sources=src());m['commands'].append(e);save();print('START',name,flush=True)
        prior_log=out/'logs'/f'{name}.log'
        if prior_log.exists():
            prior_log.rename(out/'logs'/f'{name}-{dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")}.log')
        with (out/'logs'/f'{name}.log').open('w') as log: rc=subprocess.call(cmd,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
        e.update(returncode=rc,elapsed_seconds=time.time()-e['started']);save()
        if rc: raise RuntimeError(f'{name} failed ({rc}); see {out}/logs/{name}.log')
        print('DONE',name,round(e['elapsed_seconds']),flush=True)
    save()
    try:
        if 'experiments' in a.stages: run('verify-inputs',[sys.executable,'experiments/verify_inputs.py'])
        if 'experiments' in a.stages: run('experiments',[sys.executable,'experiments/run_experiments.py',*BLOCKS])
        if 'adaptive' in a.stages: run('adaptive',[sys.executable,'experiments/run_adaptive.py','p1','p2','delta','horizon'])
        if 'checks' in a.stages:
            run('unit-tests',[sys.executable,'-m','unittest','discover','-s','experiments','-p','test_main.py'])
            run('regression',[sys.executable,'experiments/merge_check.py'])
        if 'figures' in a.stages:
            # Hand-authored vector diagrams are manuscript inputs, not run outputs.
            for diagram in (PAPER/'figures').glob('*.tex'):
                shutil.copy2(diagram, out/'figures'/diagram.name)
            run('figures',[sys.executable,'experiments/make_figures.py'])
            run('safety-tables',[sys.executable,'experiments/safety_tables.py'])
            run('matched-batch-diagnostics',[sys.executable,'experiments/matched_tests.py'])
        if 'build' in a.stages:
            build=out/'paper';build.mkdir(exist_ok=True)
            for p in PAPER.iterdir():
                if p.is_file() and p.suffix in ['.tex','.sty','.bst','.bib']: shutil.copy2(p,build/p.name)
            shutil.copytree(PAPER/'sections',build/'sections',dirs_exist_ok=True)
            # E1 to E3 have their own drivers (see README.md): their stored macros and tables are inputs here.
            (build/'results'/'tables').mkdir(parents=True,exist_ok=True)
            for p in [PAPER/'results'/'macros_studies.tex',*(PAPER/'results'/'tables').glob('e[123]_*.tex')]:
                shutil.copy2(p,build/p.relative_to(PAPER))
            shutil.copytree(out/'results',build/'results',dirs_exist_ok=True)
            shutil.copytree(out/'figures',build/'figures',dirs_exist_ok=True)
            run('latexmk',['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex'],build)
        m['status']='completed'
        m['full_pipeline']=set(a.stages)==set(STAGES)
    except BaseException as e: m.update(status='failed',error=str(e));raise
    finally:
        m['finished']=dt.datetime.now(dt.timezone.utc).isoformat()
        complete_metadata(m,out)
        m['artifacts']={str(p.relative_to(out)):sha(p) for d in ['results','figures'] for p in (out/d).rglob('*') if p.is_file()};m['final_sources']=src();save()
    print(out,flush=True)
if __name__=='__main__': main()
