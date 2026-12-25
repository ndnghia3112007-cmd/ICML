"""Coverage by cell, exact unsafe intervals, and provenance."""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from scipy.stats import beta
import run_experiments as RE
R=Path(RE.OUT); TAB=R/'tables';TAB.mkdir(exist_ok=True)

def cp(k,n):return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]
def bootstrap_difference(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);d=a-b
    rng=np.random.default_rng(20261108);vals=d[rng.integers(len(d),size=(2000,len(d)))].mean(1)
    return dict(mean=float(d.mean()),ci95=np.quantile(vals,[.025,.975]).tolist(),paired=True)
def load(n):return json.loads((R/f'{n}.json').read_text())
def table(path,caption,label,columns,headers,lines):
    (TAB/path).write_text('\\begin{table}[p]\n\\centering\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n\\caption{'+caption+'}\\label{'+label+'}\n\\begin{tabular}{'+columns+'}\n\\toprule\n'+headers+' \\\\\n\\midrule\n'+'\n'.join(lines)+'\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
def main():
    uncertainty=[];provenance={};inputs={}
    for p in sorted(R.glob('*.json')):
        if p.name in ['unsafe_uncertainty.json','safety_provenance.json','headline_changes.json']:continue
        data=json.loads(p.read_text());inputs[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        if not isinstance(data,list):continue
        for i,r in enumerate(data):
            if not isinstance(r,dict) or 'unsafe_any' not in r:continue
            k=int(sum(r['unsafe_any']));n=len(r['unsafe_any'])
            uncertainty.append(dict(file=p.name,row=i,identity={x:r[x] for x in ['pop','method','variant','eps','c','T','protocol','delta','q','lower_risk'] if x in r},unsafe=k,streams=n,proportion=k/n,ci95=cp(k,n)))
    (R/'unsafe_uncertainty.json').write_text(json.dumps(uncertainty,indent=2)+'\n')
    # Two readable tables expose uncertainty for every main-table cell in the PDF.
    fp=load('figure_provenance')
    cells=[x for x in fp['cells'] if x['generator']=='tab_main_real']
    if len(cells)!=90:raise ValueError(f'Expected 90 full/compact main-table cells, found {len(cells)}')
    uncertainty_index={(x['file'],x['row']):x for x in uncertainty}
    safety_files=[]
    labels=['Banking/TF-IDF','Banking/BGE','CLINC/TF-IDF','CLINC/BGE','Civil/TF-IDF','Router']
    names={'ac':r'\AC','ac_fs':r'\AC-FS','ac2':r'\ACtwo','ac2_fs':r'\ACtwo-FS',
           'ac2_fs_kappa':r'\ACtwo-FS, plug-in slope','full':'Full feedback','naive_pt':'Pointwise',
           'etc':'Explore then commit','ltt':'Offline union','ltt_fs':'Offline FS',
           'ltt_cap':'Capped union','ltt_dbl':'Doubling union','ltt_fs_dbl':'Doubling FS','ltt_fs_cap':'Capped FS','plugin':'Uncertified plug-in'}
    for part in range(2):
        lines=[];refs=[]
        for start in range(0,len(cells),6):
            row=cells[start:start+6];key=row[0]['identity'].get('variant',row[0]['identity']['method'])
            vals=[]
            for c in row[part*3:part*3+3]:
                x=uncertainty_index[(c['source'],c['row'])];lo,hi=x['ci95']
                vals.append(f"{100*x['proportion']:.1f} [{100*lo:.1f},{100*hi:.1f}]")
                refs.append(dict(source=c['source'],row=c['row']))
            lines.append(names[key]+' & '+' & '.join(vals)+r' \\')
        path=f'safety_counts_{part}.tex';safety_files.append(path)
        table(path,'Unsafe-stream percentages and exact 95\\% intervals for the main comparison. Each interval conditions on its finite pool and does not represent model retraining.','tab:headline-safety-'+str(part),'lccc','Method & '+' & '.join(labels[part*3:part*3+3]),lines)
        provenance[path]=refs
    (TAB/'safety_counts.tex').write_text('\n'.join('\\input{results/tables/'+p+'}' for p in safety_files)+'\n')
    display_methods={'ac':r'\AC','ac_fs':r'\AC-FS','ac2':r'\ACtwo','ac2_fs':r'\ACtwo-FS','ltt':'Offline union','ltt_fs':'Offline FS','ltt_cap':'Capped union','ltt_fs_cap':'Capped FS','etc':'Explore then commit'}
    files=[]
    for protocol,fn in [('P1','adaptive'),('P2','adaptive_P2')]:
        data=load(fn);lines=[];refs=[]
        for pn,e in [('router',.03),('workflow',.05)]:
            for c in [.3,1.]:
                for m in ['ac','ac_fs','ac2','ac2_fs','ltt','ltt_fs','ltt_cap','ltt_fs_cap','etc']:
                    matches=[(i,r) for i,r in enumerate(data) if r['pop']==pn and r['eps']==e and r['c']==c and r['variant']==m]
                    if len(matches)!=1:raise ValueError(f'coverage cell missing/duplicated {protocol,pn,e,c,m}')
                    i,r=matches[0];k=sum(r['unsafe_any']);n=len(r['unsafe_any']);lo,hi=cp(k,n)
                    lines.append(f"{pn} & {e:.2f} & {c:.1f} & {display_methods[m]} & {100*np.mean(r['cost'])/r['T']:.2f} & {k}/{n} & [{100*lo:.2f}, {100*hi:.2f}] \\\\")
                    refs.append(dict(source=fn+'.json',row=i))
        path=f'safety_coverage_{protocol}.tex';files.append(path)
        table(path,f'Extended AC+ coverage ({protocol}). Cost is normalized regret in percent; unsafe-stream proportions have exact 95\\% intervals. Repeated streams condition on fixed populations.','tab:coverage-'+protocol,'lrrlrrl',r'Population & $\eps$ & $c$ & Method & Cost (\%) & Unsafe & CI (\%)',lines)
        provenance[path]=refs
    (TAB/'safety_coverage.tex').write_text('\n'.join('\\input{results/tables/'+p+'}' for p in files)+'\n')
    (R/'safety_provenance.json').write_text(json.dumps(dict(inputs=inputs,tables=provenance),indent=2)+'\n')
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--compare-dir',type=Path);args=ap.parse_args()
    if args.compare_dir is None:return
    old=args.compare_dir
    changes=[]
    compared=['main','main_tuned','real','real_tuned','adaptive']
    for fn in compared:
        original=json.loads((old/f'{fn}.json').read_text());new=load(fn)
        keys=['pop','method','variant','eps','c','T','protocol','drift','gmult','noise_cal','noise_mode','noise']
        for i,r in enumerate(new):
            same=[o for o in original if all(o.get(k)==r.get(k) for k in keys)]
            if len(same)==1:
                before=float(np.mean(same[0]['cost']));after=float(np.mean(r['cost']))
                changes.append(dict(source=fn+'.json',row=i,identity={k:r[k] for k in keys if k in r},old_cost=before,new_cost=after,difference=after-before))
    (R/'headline_changes.json').write_text(json.dumps(changes,indent=2)+'\n')
    import re
    pattern=re.compile(r"\\newcommand\{\\([^}]+)\}\{(.*)\}")
    readmac=lambda p:dict(pattern.findall(p.read_text()))
    before=readmac(old/'macros.tex');after=readmac(R/'macros.tex')
    macro_changes=[dict(macro=k,old=before.get(k),new=after.get(k)) for k in sorted(before.keys()|after.keys()) if before.get(k)!=after.get(k)]
    (R/'headline_macro_changes.json').write_text(json.dumps(macro_changes,indent=2)+'\n')

if __name__=='__main__':main()
