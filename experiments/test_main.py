"""Checks of the engines, the metrics, the proof arithmetic, E1 to E3 and the archive."""
import unittest
import numpy as np
import populations as P

class OriginalTests(unittest.TestCase):
    def test_figures_require_inputs(self):
        import os,subprocess,sys,tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            env=dict(os.environ,JEV_RESULTS_DIR=d,JEV_FIGURES_DIR=d)
            p=subprocess.run([sys.executable,str(Path(__file__).with_name('make_figures.py'))],env=env,capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn('Required reproduction input missing',p.stderr)
    def test_incomplete_or_corrupt_result_rejected(self):
        from validate_results import validate_rows
        r=dict(pop='test',c=.3,cost=[1.3],short=[1.],audits=[1],unsafe_any=[0],streams=1)
        validate_rows('test',[r],1)
        with self.assertRaises(ValueError):validate_rows('test',[r],2)
        with self.assertRaises(ValueError):validate_rows('test',[r,r],2)
        with self.assertRaises(ValueError):validate_rows('test',[dict(r,cost=[1.])],1)
    def test_declared_pool_inputs(self):
        from pathlib import Path
        from verify_inputs import verify
        import populations
        self.assertEqual(sorted(verify(populations.DATA)),sorted(p.name for p in Path(populations.DATA).glob('*.npz')))
    def test_changed_score_coverage(self):
        from engine import _phase_setup
        pop=dict(v=np.array([.1,.1,.2,.9]),L=np.array([0.,0.,0.,1.]))
        phi,ts=P.truth(pop,.1);d=_phase_setup(pop,.1,10,phi,ts)
        self.assertEqual(d["coverage"][2],.75)
        self.assertEqual(d["oracle_coverage"],.75)
    def test_oracle_respects_score_ties(self):
        pop=dict(v=np.array([.1,.2,.2]),L=np.array([0.,0.,1.]))
        phi,ts=P.truth(pop,.1)
        self.assertEqual(ts,.1)
        self.assertLessEqual(float(phi(ts)),1e-12)
    def test_exact_finite_pool_cost(self):
        import engine
        pop=dict(v=np.array([.1,.1,.2,.9]),L=np.array([0.,0.,0.,1.]))
        phi,ts=P.truth(pop,.1)
        for fn,method in [(engine.run,'ac'),(engine.run2,'ac2')]:
            r=fn(pop,.1,100,2,method,K=100,c=.3,Phi=phi,tau_star=ts)
            np.testing.assert_allclose(r['short'],75.)
    def test_engine_grid_boundaries(self):
        from engine import grid_bins
        v=np.array([.07,np.nextafter(.07,0),np.nextafter(.07,1),1.])
        np.testing.assert_array_equal(grid_bins(v,100),[7,7,8,100])
    def test_stationary_acplus_path(self):
        import run_adaptive as RA
        r=RA.one(('ac2_fs','router',.03,1000,2,.3,RA.seed_for('router',.03,.3),1.,{'protocol':'P1'}))
        np.testing.assert_allclose(np.asarray(r['short'])+.3*np.asarray(r['audits']),r['cost'])
    def test_proof_constants(self):
        self.assertLess(2+np.sqrt(24),7)
        self.assertLess(4/3+np.sqrt(40/3)+8,13)
        self.assertLess(np.sqrt(8)+np.sqrt(32),8.5)
        self.assertLess(4+np.sqrt(24)+8,17)
        self.assertLess((6+np.sqrt(74))**2,214)
        self.assertLess(4.5*3.5**(2/3),10.4)
        self.assertLess(3*3.5**(2/3),7)
        self.assertLess(3.5*(3.45*2**(1/3)+1.6),21)
        for x in np.geomspace(.001,100,40):
            for v in np.geomspace(.001,100,20):
                b=2;a=np.sqrt(2*v*x)+2*b*x/3
                self.assertGreaterEqual(a*a-2*x*(v+b*a/3),-1e-9)
class FigureTests(unittest.TestCase):
    def test_fig3_link(self):
        # the curves of the figure on links are those of the stored summary
        import fig3_link as F
        with open(F.FIG,encoding="utf-8") as f:fig=f.read()
        self.assertEqual(F.render(fig),fig)
    def test_fig1_slack(self):
        # the curves of Figure 1 and every number quoted with it come from the simulator
        import fig1_slack as F
        from pathlib import Path
        paper=Path(__file__).resolve().parents[1]
        fig=(paper/'figures'/'fig1-slack.tex').read_text(encoding='utf-8')
        self.assertEqual(F.render(fig),fig)                                  # curves are up to date
        x,e,e2,k=F.curves(); f=F.facts()
        self.assertTrue(np.allclose(np.diff(e2[k:]),np.diff(e[k:])))         # same free labels above .70
        self.assertTrue(np.all(e2[k//10:k+1]<=F.EPS*x[k//10:k+1]))           # the copy is safe at .70 too
        intro=' '.join((paper/'sections'/'01-introduction.tex').read_text(encoding='utf-8').split())
        self.assertIn(f"About ${f['errors']:.0f}$ of these are misrouted",intro)
        self.assertIn(f"allows ${f['allowed']:.0f}$. The difference of ${f['slack']:.0f}$",intro)
        self.assertIn(f"from ${f['limit']:.2f}$ to ${f['limit_twice']:.2f}$".replace('$0.','$.'),intro)
        self.assertIn(f"about ${f['errors']/20:.1f}$ errors per $1{{,}}000$ tickets in the first case "
                      f"and ${f['errors_twice']/20:.1f}$",intro)
        for t in (f"slack ${f['slack']:.0f}$",f"${f['allowed']:.0f}$ allowed",f"${f['errors']:.0f}$ hidden",
                  f"{f['limit']:.2f}"[1:],f"{f['limit_twice']:.2f}"[1:]):
            self.assertIn(t,fig)

class E2Tests(unittest.TestCase):
    """Tests required by the E2 contract (results/e2-batchrule-20261210/README.md, section 6)."""
    def test_e2_driver_matches_engine(self):
        # Test 1: same item draws as buy(); k, audits, unsafe exact; cost to 1e-9 relative.
        import engine,run_e2 as R2
        for j in (11,15):                                     # TicketRouter / TicketWorkflow, eps 5%, c 0.3
            cs=R2.cell_setup(j);pop=R2.RX.pop(cs['pool']);eps,c=cs['eps'],cs['c']
            Phi,ts=P.truth(pop,eps)
            for method in ('ltt','ltt_fs','ltt_cap','ltt_fs_cap'):
                n=R2.RX.defaults(method,eps,c)['n_cal'];seed=4242+j
                ref=engine.run(pop,eps,R2.T,20,method,c=c,K=R2.K,delta=R2.DELTA,seed=seed,params={'n_cal':n},
                               Phi=Phi,tau_star=ts,record=True)
                k_ref=np.rint(ref['traj'][-1][1]*R2.K).astype(int)
                v,L,b=R2.draw(cs['ph'],np.random.default_rng(seed),(20,n))
                k=R2.certify(v,L,b,eps,R2.family(method),cs['binary'],chunk=1)
                got=R2.batch_cost(k,n,0,c,cs['ph'])
                np.testing.assert_array_equal(k,k_ref)
                np.testing.assert_array_equal(ref['audits'],np.full(20,float(n)))
                np.testing.assert_array_equal(ref['unsafe_any'],got['unsafe'])
                np.testing.assert_allclose(got['cost'],ref['cost'],rtol=1e-9,atol=0)
            self.assertEqual(cs['binary'],j==11)
    def test_e2_kappa_hat_by_hand(self):
        # Test 2: plug-in slope on hand-built pilots (eps 0.1, K 200, rho 0.05: kk = k_hat - 10).
        from run_e2 import kappa_hat
        def pilot(*groups):
            v=np.concatenate([np.full(n,x) for n,x,_ in groups]);L=np.concatenate([np.full(n,float(l)) for n,_,l in groups])
            return v,L
        # P = -5 on bins 50..99, +4 from bin 100: k_hat 99, kk 89, kappa = 5/(1000*0.05) = 0.1 (interior)
        a=pilot((50,.25,0),(10,.5,1),(940,1.,1))
        self.assertAlmostEqual(float(kappa_hat(*a,.1)[0]),.1,places=12)
        # P = -0.2: slope 0.004, clipped up to 0.05
        b=pilot((2,.25,0),(1,.5,1),(997,1.,1))
        self.assertEqual(float(kappa_hat(*b,.1)[0]),.05)
        # P = -6 with m = 100: slope 1.2, clipped down to 1
        cc=pilot((60,.25,0),(10,.5,1),(30,1.,1))
        self.assertEqual(float(kappa_hat(*cc,.1)[0]),1.)
        # first loss at bin 5: k_hat 4, kk -6 < 1, so kappa = kap_hi (shown with kap_hi 0.7 as well)
        d=pilot((1,.025,1),(99,1.,1))
        self.assertEqual(float(kappa_hat(*d,.1)[0]),1.)
        self.assertEqual(float(kappa_hat(*d,.1,hi=.7)[0]),.7)
        # boundary kk = 1: first loss at bin 12, k_hat 11, P_1 = 0, slope 0, clipped up to 0.05
        e=pilot((1,.06,1),(99,1.,1))
        self.assertEqual(float(kappa_hat(*e,.1)[0]),.05)
        # rows are independent pilots
        np.testing.assert_allclose(kappa_hat(np.stack([a[0],b[0]]),np.stack([a[1],b[1]]),.1),[.1,.05],rtol=1e-12)
    def test_e2_design_table(self):
        # Test 3: section 2 table, number by number.
        import json,os,run_e2 as R2
        want={1:(.844,.144,32940,5000,4998,7018,6215,8727),2:(.844,.144,14762,5000,2240,3145,2785,3911),
              3:(.926,.199,32940,5000,4998,7018,5010,7035),4:(.926,.199,14762,5000,2240,3145,2246,3153),
              5:(.973,.239,32940,5000,4998,7018,4435,6227),6:(.973,.239,14762,5000,2240,3145,1988,2791),
              7:(1.,None,32940,5000,4998,7018,1710,2400),8:(1.,None,14762,5000,2240,3145,766,1076),
              9:(.927,.146,32940,5000,4998,7018,6170,8664),10:(.927,.146,14762,5000,2240,3145,2765,3883),
              11:(.883,.268,39054,5000,5926,8321,4878,6849),12:(.883,.268,17502,5000,2656,3729,2186,3070),
              13:(.815,.104,32940,5000,4998,7018,7749,10881),14:(.815,.104,14762,5000,2240,3145,3473,4876),
              15:(.801,.141,39054,5000,5926,8321,7472,10492),16:(.801,.141,17502,5000,2656,3729,3349,4702)}
        rows={r['j']:r for r in R2.design_table()}
        self.assertEqual(sorted(rows),list(range(1,17)))
        for j,(ts,kap,ns,cap,f2,u2,fk,uk) in want.items():
            r=rows[j]
            self.assertEqual(round(r['tau_star'],3),ts)
            self.assertEqual(None if r['kappa_pool'] is None else round(r['kappa_pool'],3),kap)
            self.assertEqual((r['n_star'],r['n_cap'],r['nH_fixed_fs'],r['nH_fixed_union'],r['nH_pool_fs'],r['nH_pool_union']),
                             (ns,cap,f2,u2,fk,uk))
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','real_stats.json')) as f:stats=json.load(f)
        for j in range(1,11):
            k=stats[R2.CELLS[j][0]]['kap0.03']
            if np.isnan(k):self.assertIsNone(rows[j]['kappa_pool'])
            else:self.assertAlmostEqual(rows[j]['kappa_pool'],k,places=12)
        far=[j for j,r in rows.items() if r['kappa_pool'] is not None and abs(r['kappa_pool']-.2)>=.05]
        self.assertEqual(far,R2.PRED_CELLS[5])
        for j,kap in ((101,.027),(102,.027),(103,.045),(104,.045)):
            self.assertEqual(round(R2.cell_setup(j)['kappa_pool'],3),kap)
    def test_e2_resume_identical(self):
        # Test 4: a run cut after one cell and finished with --resume writes the same bytes.
        import os,subprocess,sys,tempfile
        from pathlib import Path
        script=str(Path(__file__).with_name('run_e2.py'));env=dict(os.environ,JEV_PROCS='2')
        def run(out,*extra,check=True):
            return subprocess.run([sys.executable,script,'run','--cells','101-104','--streams','3','--out',out,*extra],
                                  env=env,capture_output=True,text=True,check=check)
        with tempfile.TemporaryDirectory() as d:
            full,part=os.path.join(d,'full'),os.path.join(d,'part')
            run(full);run(part,'--limit','1')
            self.assertEqual(sorted(os.listdir(os.path.join(part,'raw'))),['cell-101.json'])
            Path(part,'raw','cell-103.json.tmp').write_text('{"cut short')
            self.assertNotEqual(run(part,check=False).returncode,0)          # no silent overwrite
            run(part,'--resume')
            names=sorted(x for x in os.listdir(os.path.join(full,'raw')) if x.endswith('.json'))
            self.assertEqual(names,[f'cell-{j}.json' for j in (101,102,103,104)])
            self.assertEqual(sorted(x for x in os.listdir(os.path.join(part,'raw')) if x.endswith('.json')),names)
            for x in names:
                self.assertEqual(Path(full,'raw',x).read_bytes(),Path(part,'raw',x).read_bytes())
            self.assertNotEqual(subprocess.run([sys.executable,script,'run','--cells','1','--streams','3','--out',d],
                                               env=env,capture_output=True).returncode,0)   # evaluation cells need freeze.json
            # pilot-summary -> freeze -> summary code path, on the LinearRisk cells only
            import json,run_e2 as R2
            subprocess.run([sys.executable,script,'pilot-summary','--out',full],env=env,check=True,capture_output=True)
            subprocess.run([sys.executable,script,'freeze','--pilot',full,'--out',d,'--code-commit','test'],env=env,check=True,capture_output=True)
            fz=json.loads(Path(d,'freeze.json').read_text())
            self.assertEqual(fz['config'],R2.config(200));self.assertEqual(sorted(map(int,fz['cells'])),list(range(1,17)))
            self.assertIn(fz['m_star'],R2.M_GRID)
            sm=R2.summarize(R2.load_raw(full,R2.PILOT),fz['m_star'])
            self.assertEqual(sm['macros']['EpCells'],'4')
            self.assertEqual(sm['result']['fs']['wins']+sm['result']['fs']['fails'],4)
            self.assertEqual(len(sm['paired']['101']),8)
    def test_e2_decision_rules(self):
        # Primary criterion, unusable rule and m rule on hand-made numbers.
        import run_e2 as R2
        from safety_tables import cp
        st=lambda cost,ok=True:dict(cost=cost,usable=ok)
        g=R2.cell_gap({'ltt_fs_nh@m500':st(1.),'ltt_fs_cap':st(.6),'ltt_fs':st(.4,False),'ltt_fs_nh_fixed':st(.8)},'fs','ltt_fs_nh@m500')
        self.assertAlmostEqual(g['gap'],.4);self.assertTrue(g['win'])
        g=R2.cell_gap({'ltt_nh@m500':st(1.),'ltt_cap':st(.5),'ltt':st(.9),'ltt_nh_fixed':st(.75)},'union','ltt_nh@m500')
        self.assertEqual(g['gap'],.5);self.assertTrue(g['win'])              # gap 0.5 counts as a win
        g=R2.cell_gap({'ltt_nh@m500':st(1.),'ltt_cap':st(.4375),'ltt':st(.9),'ltt_nh_fixed':st(.75)},'union','ltt_nh@m500')
        self.assertFalse(g['win'])                                           # gap 0.5625
        g=R2.cell_gap({'ltt_fs_nh@m500':st(.1,False),'ltt_fs_cap':st(.6),'ltt_fs':st(.4),'ltt_fs_nh_fixed':st(.8)},'fs','ltt_fs_nh@m500')
        self.assertFalse(g['win']);self.assertIsNone(g['gap'])
        for u in (0,5,10,17,25):
            d=dict(cost=[1.]*200,unsafe=[1]*u+[0]*(200-u),n=[1]*200,audit=[0.]*200,short=[0.]*200,pilot=[0.]*200,kappa=[None]*200)
            self.assertEqual(R2.method_stats(d)['usable'],not cp(u,200)[0]>.05)
        def raw(scores):
            out={}
            for j in R2.PILOT:
                out[j]={'methods':{}}
                for m,s in scores.items():
                    for meth in R2.PILOTED:out[j]['methods'][f'{meth}@m{m}']={'cost':[s*R2.T/100]*4}
            return out
        self.assertEqual(R2.pilot_choice(raw({500:1.,1000:.96,2000:.92}))[1],1000)
        self.assertEqual(R2.pilot_choice(raw({500:.9,1000:.96,2000:.92}))[1],500)
        self.assertEqual(R2.pilot_choice(raw({500:1.,1000:.99,2000:.9}))[1],2000)
        # predictions: strict majority of each prediction's cells
        cell=lambda:{'ltt_fs_nh@m1000':dict(cost=1.,n_median=4000.),'ltt_nh@m1000':dict(cost=.9),
                     'ltt_fs_cap':dict(cost=1.2),'ltt_fs':dict(cost=2.),'ltt_fs_nh_fixed':dict(cost=1.1)}
        stt={j:cell() for j in R2.EVAL}
        pr=R2.predictions(stt,1000)
        self.assertEqual({p:pr[p]['verdict'] for p in pr},{'1':True,'2':True,'3':False,'4':True,'5':True})
        for j in (2,4,6,8):stt[j]['ltt_fs_cap']['cost']=.8                   # 4 of 8 is not a majority
        self.assertFalse(R2.predictions(stt,1000)['2']['verdict'])

    def test_macros_render(self):
        # render_macros.py changes only macro values, keeps comments, and is idempotent
        import render_macros as RR
        from pathlib import Path
        src=Path(__file__).resolve().parents[1]/'results'/'macros_studies.tex'
        text=src.read_text(encoding='utf-8')
        vals=dict(EpCells='16',EpTol='0.5',EpWins='4',EpFails='12',EpGapMax='1.47',EpWinsU='6',EpFailsU='10',EpGapMaxU='-0.20')
        new,done=RR.render(text,vals)
        self.assertEqual(sorted(done),sorted(vals))
        self.assertIn('\\newcommand{\\EpWins}{4}    % cells with gap <= tolerance, FS family',new)
        self.assertIn('\\newcommand{\\EpGapMaxU}{\\ensuremath{-0.20}}',new)
        sl=next(l for l in text.split('\n') if l.startswith('\\newcommand{\\SlOneLo}'))
        self.assertIn(sl,new)                                                # macros not in vals untouched
        self.assertEqual(len(new.split('\n')),len(text.split('\n')))
        again,_=RR.render(new,dict(vals,EpWins='5'))
        self.assertIn('\\newcommand{\\EpWins}{5}',again)
        again,done2=RR.render(new,dict(EpGapMaxU='1.10'))                    # a wrapped negative can be re-rendered
        self.assertEqual(done2,['EpGapMaxU'])
        self.assertIn('\\newcommand{\\EpGapMaxU}{1.10}',again)
        big,_=RR.render('\\newcommand{\\EpMStar}{1{,}000} % m',dict(EpMStar='2{,}000'))   # thousands separator
        self.assertEqual(big,'\\newcommand{\\EpMStar}{2{,}000} % m')
        pend,_=RR.render('\\newcommand{\\SlOneLo}{\\notrendered}   % c',dict(SlOneLo='0.66'))
        self.assertEqual(pend,'\\newcommand{\\SlOneLo}{0.66}   % c')

    def test_e1_slopes(self):
        # archived files, slopes.json reproduces from rates.json, macros follow the reading rule
        import e1_slopes as E1, render_macros as RR, json
        from pathlib import Path
        sources=E1.check_sources()
        R,stored=E1.load_json('results/rates.json'),E1.load_json('results/slopes.json')
        _,diff=E1.check_reproduction(R,stored)
        self.assertLessEqual(diff,E1.TOL)
        pools=[p for p,_ in E1.POOLS]
        one=[stored[f'{p}|{m}'][0] for p in pools for m in ('ac','ac_fs','xu')]
        full=[stored[f'{p}|full'][0] for p in pools]
        want=dict(SlOneLo=f'{min(one):.2f}',SlOneHi=f'{max(one):.2f}',SlFullLo=f'{min(full):.2f}',SlFullHi=f'{max(full):.2f}')
        self.assertLess(stored['router|etc'][0],min(one))                    # ETC would widen the range
        sm=json.loads((Path(E1.OUT)/'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(sm['macros'],want)
        self.assertEqual({k:v['sha256'] for k,v in sm['sources'].items()},sources)
        self.assertEqual(RR.e1_values(),want)
        self.assertEqual(Path(E1.TABLE).read_text(encoding='utf-8'),E1.table_rows(sm))
        self.assertNotIn('0.36',E1.table_rows(sm))
        man=json.loads((Path(E1.OUT)/'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(set(man['files']),{'README.md','summary.json','report.md','environment.txt'})

    def test_e2_paper(self):
        # section-6 macros and tables regenerate from summary.json and explore/cells13_16.json
        import e2_report as ER, render_macros as RR, json, os
        from pathlib import Path
        sm,ex=ER.load('summary.json'),ER.load(os.path.join('explore','cells13_16.json'))
        m=ER.paper_macros(sm,ex)                                             # raises if groups differ from GROUP_A/B
        pm=json.loads((Path(ER.OUT)/'paper_macros.json').read_text(encoding='utf-8'))
        self.assertEqual(pm['macros'],m)
        self.assertEqual((m['EpGroupA'],m['EpGroupB']),(str(len(ER.GROUP_A)),str(len(ER.GROUP_B))))
        self.assertEqual(int(m['EpGroupA'])+int(m['EpGroupB']),int(sm['macros']['EpFails']))
        self.assertEqual(set(pm['exploratory']),{k for k in m if k.startswith(('EpZero','EpRFirst','EpBestRatio'))}
                         |{'EpCellsIn','EpWinsIn','EpCheaperIn'})
        for name,rows in (('e2_main.tex',ER.main_rows(sm)),('e2_fs.tex',ER.full_rows(sm,'fs')),
                          ('e2_union.tex',ER.full_rows(sm,'union')),('e2_pred.tex',ER.pred_rows(sm))):
            self.assertEqual((Path(ER.TAB)/name).read_text(encoding='utf-8'),rows)
        self.assertEqual(ER.main_rows(sm).count('\n'),8)
        vals=RR.e2_values()
        self.assertTrue(set(m)<=set(vals))
        fz=json.loads((Path(ER.OUT)/'freeze.json').read_text(encoding='utf-8'))
        self.assertEqual(vals['EpWinsNeed'],str(fz['primary']['wins_needed']))   # contract target, not a result
        tex=(Path(__file__).resolve().parents[1]/'results'/'macros_studies.tex').read_text(encoding='utf-8')
        new,done=RR.render(tex,{**vals,**RR.e1_values()})
        self.assertEqual(new,tex)                                            # macros_studies.tex is up to date
        self.assertEqual(sorted(done),sorted({**vals,**RR.e1_values()}))
        import text_numbers as TN                                            # numbers from formulas (text_numbers.py)
        tv=RR.text_values();self.assertEqual(tv,TN.compute()['macros'])
        new,done=RR.render(tex,tv);self.assertEqual((new,sorted(done)),(tex,sorted(tv)))
        self.assertEqual(vals['EpWins'],vals['EpWinsU'])                     # "with each of two calibration tests" (abstract)
        self.assertEqual(float(vals['EpPilotCost']),2*float(vals['EpTol']))  # "twice the tolerance" (section 6)
    def test_e2_appendix_claims(self):
        # appendix C.4 on the paired intervals, the clip floor and the count without cells 7 and 8,
        # recomputed from the raw streams
        import e2_report as ER, run_e2 as R2, os
        import numpy as np
        from safety_tables import bootstrap_difference
        sm=ER.load('summary.json');m=ER.paper_macros(sm,ER.load(os.path.join('explore','cells13_16.json')))
        near,above,cheaper,meet=[],[],[],[]
        for j in R2.EVAL:
            meth=ER.load(os.path.join('raw',f'cell-{j}.json'))['methods']
            cost={k:100*np.asarray(meth[k]['cost'])/R2.T for k in ('ltt_fs_nh@m1000','ltt_fs_cap','ltt_fs','ltt_fs_nh_fixed')}
            rule=cost.pop('ltt_fs_nh@m1000');best=min(cost,key=lambda k:cost[k].mean());gap=rule.mean()-cost[best].mean()
            lo,hi=sm['paired'][str(j)][f'ltt_fs_nh@m1000 - {best}']['ci95']
            if j in (1,9):                                                   # the stored interval is reproducible
                lo2,hi2=bootstrap_difference(rule,cost[best])['ci95']
                self.assertAlmostEqual(lo,lo2,9);self.assertAlmostEqual(hi,hi2,9)
            if lo<=R2.TOL<=hi:near.append(j)
            if lo>R2.TOL:above.append(j)
            if gap<0:cheaper.append(j)
            if gap<=R2.TOL:meet.append(j)
        self.assertEqual((near,cheaper),([1,9],[7]))
        self.assertEqual(above,[j for j in R2.EVAL if j not in meet])         # every miss is above the tolerance
        inner=[j for j in R2.EVAL if sm['cells'][str(j)]['tau_star']<1]
        self.assertEqual([j for j in R2.EVAL if j not in inner],[7,8])
        self.assertEqual((m['EpCellsIn'],m['EpWinsIn'],m['EpCheaperIn'],m['EpCiNear']),
                         (str(len(inner)),str(len(set(inner)&set(meet))),'0','2'))
        share=lambda f,j,k:np.mean(np.asarray(ER.load(os.path.join(*f,f'cell-{j}.json'))['methods'][k]['kappa'])<.05+1e-9)
        dev=[share(('pilot','raw'),j,f'ltt_fs_nh@m{q}') for j in R2.PILOT for q in R2.M_GRID]
        self.assertEqual((m['EpClipDevLo'],m['EpClipDevHi']),(f'{100*min(dev):.1f}',f'{100*max(dev):.1f}'))
        ev={j:share(('raw',),j,'ltt_fs_nh@m1000') for j in R2.EVAL}
        self.assertEqual(m['EpClipRegMax'],f'{100*max(ev[j] for j in range(1,13)):.1f}')
        self.assertEqual((m['EpClipHardLo'],m['EpClipHardHi']),tuple(f'{100*f(ev[j] for j in range(13,17)):.1f}' for f in (min,max)))
    def test_burn_in_example(self):
        # the example of the burn-in of thm:upper in appendix A (condition of step 5 and gamma-star)
        from pathlib import Path
        tex=(Path(__file__).resolve().parents[1]/'sections'/'A-proofs-upper.tex').read_text(encoding='utf-8')
        eps=kap=.1;rho=.0625;lbar=35.
        A=max(784*eps*lbar/(kap*rho)**2,52*lbar/(kap*rho))
        self.assertAlmostEqual(A,70246400,3);self.assertIn('A^\\bullet=784\\cdot.1\\cdot35\\cdot(.00625)^{-2}=70{,}246{,}400',tex)
        self.assertAlmostEqual(784*.1*35*.00625**-2,A,3)
        g=lambda q:7*(eps*lbar/q)**.5+13*lbar/q
        for c,txt in ((.3,'2.7'),(1.,'9.0')):
            gam=(3.5*(eps*lbar)**.5/(kap*c))**(2/3);t0=max(A,(A/gam)**1.5)
            self.assertEqual(f'{t0/1e9:.1f}',txt);self.assertIn(f'${txt}\\cdot10^9$',tex.replace('about ',''))
            self.assertLessEqual(g(min(t0,gam*t0**(2/3))),kap*rho/2)
    def test_discussion_batch_claims(self):
        # the sentences on batch size in section 7 hold in tab:real and in E2 (FS family)
        import e2_report as ER, re
        from pathlib import Path
        rows={}
        for line in (Path(ER.TAB)/'main_real_compact.tex').read_text(encoding='utf-8').splitlines():
            c=line.split('&')
            if len(c)==7: rows[c[0].strip()]=[float(re.match(r'\s*([\d.]+)',x).group(1)) for x in c[1:]]
        for cap,online in (('Capped batch (LTT-FS, 5{,}000 labels)',r'\ACtwo-FS (ours)'),
                           ('Capped batch (union, 5{,}000 labels)',r'\ACtwo (ours, union)')):
            self.assertTrue(all(a<b for a,b in zip(rows[cap],rows[online])))    # c=0.3, six populations
        sm=ER.load('summary.json')
        cost=lambda i,k: sm['table'][str(i)][k]['cost']
        for i in range(1,13):                                                # five real pools, Router at 5%
            c=sm['cells'][str(i)]
            self.assertTrue(c['eps']==(.05 if c['pool']=='router' else .03) and c['pool']!='workflow')
            if c['c']==1: self.assertGreater(cost(i,'ltt_fs_cap'),cost(i,'ltt_fs_nh_fixed'))
        for i in range(13,17):                                               # Router at 3%, Workflow
            self.assertLess(cost(i,'ltt_fs'),min(cost(i,'ltt_fs_cap'),cost(i,'ltt_fs_nh_fixed')))
            self.assertGreater(sm['cells'][str(i)]['n_star'],2*sm['cells'][str(i)]['n_cap'])


class E3Tests(unittest.TestCase):
    """Tests required by the E3 contract (results/e3-horizon-20261212/README.md, section 5)."""
    def test_e3_committed_matches_engine(self):
        # Test 1: committed batches equal engine.run at two horizons (k, audits, unsafe exact; cost 1e-9).
        import engine,run_e3 as R3
        for j in (1,4):                                       # TicketRouter / TicketWorkflow, eps 5%, c 0.3
            cs=R3.cell_setup(j);eps,c=cs['eps'],cs['c']
            for T in (10_000,30_000):
                for method in ('ltt','ltt_fs','ltt_cap','ltt_fs_cap'):
                    n=R3.committed_size(method,cs,T);seed=5151+j
                    self.assertEqual(n,R3.RX.defaults(method,eps,c)['n_cal'])
                    ref=engine.run(cs['pop'],eps,T,20,method,c=c,K=R3.K,delta=R3.DELTA,seed=seed,params={'n_cal':n},
                                   Phi=cs['Phi'],tau_star=cs['tau_star'],record=True)
                    k_ref=np.rint(ref['traj'][-1][1]*R3.K).astype(int)
                    v,L,b=R3.R2.draw(cs['ph'],np.random.default_rng(seed),(20,n))
                    k=np.array([R3.certify_committed(v[s],L[s],b[s],n,eps,R3.family(method),cs['binary']) for s in range(20)])
                    cost=c*n+T*np.maximum(cs['ph']['oracle_coverage']-cs['ph']['coverage'][k],0.)
                    np.testing.assert_array_equal(k,k_ref)
                    np.testing.assert_array_equal(ref['audits'],np.full(20,float(n)))
                    np.testing.assert_array_equal(ref['unsafe_any'],cs['ph']['unsafe'][k])
                    np.testing.assert_allclose(cost,ref['cost'],rtol=1e-9,atol=0)
    def test_e3_doubling_closed_form(self):
        # Test 2: closed-form doubling cost equals a block-by-block reference (blocks of 100 rounds, as engine.run).
        import engine,run_e3 as R3
        T=30_000
        for j in (1,4):
            cs=R3.cell_setup(j);eps,c,ph=cs['eps'],cs['c'],cs['ph']
            rec=R3.run_batch(j,streams=3,horizons=(T,))['methods']
            for m in ('ltt_fs_nh_dbl','ltt_nh_dbl','ltt_fs_dbl','ltt_dbl'):
                fam='fs' if m.startswith('ltt_fs') else 'union'
                for s in range(3):
                    v,L,b=R3.R2.draw(ph,np.random.default_rng([20261212,j,s,1]),125_000)
                    ep=engine.EProc(1,200,.05);have=0;epoch=0;nxt=0;short=0.;unsafe=False;k=0
                    for t0 in range(0,T,100):
                        if t0==nxt:
                            ln=1000*2**epoch;d=.05/((epoch+1)*(epoch+2))
                            if '_nh_' in m:
                                lg=np.log(1/d) if fam=='fs' else np.log(200/d)
                                tgt=min(max(int(np.ceil((ln*np.sqrt(2*eps*lg)/(2*c*.2))**(2/3))),500),max(500,ln//2))
                            else:tgt=int(np.ceil(engine.n_star_prop(eps,c,ln,d,200,.2)))
                            new=max(0,tgt-have)
                            if fam=='union':
                                for j0 in range(0,new,500):
                                    a,z=have+j0,have+min(j0+500,new)
                                    ep.update(L[None,a:z]-eps,b[None,a:z],np.ones((1,z-a),dtype=bool))
                            have+=new
                            k=int(ep.best_at(np.log(200/d))[0]) if fam=='union' else \
                              int(engine.ltt_fs_threshold(v[None,:have],L[None,:have],eps,200,d,50,cs['binary'])[0])
                            epoch+=1;nxt+=ln
                        short+=100*max(ph['oracle_coverage']-ph['coverage'][k],0.);unsafe|=bool(ph['unsafe'][k])
                    h=str(T)
                    self.assertEqual(rec[m]['labels'][h][s],have);self.assertEqual(rec[m]['unsafe'][h][s],int(unsafe))
                    self.assertAlmostEqual(rec[m]['short'][h][s],short,delta=1e-9*max(1.,short))
                    self.assertAlmostEqual(rec[m]['cost'][h][s],c*have+short,delta=1e-9*max(1.,c*have+short))
    def test_e3_doubling_schedule_matches_engine(self):
        # Test 3: label counts of ltt_dbl / ltt_fs_dbl equal engine.run's, thresholds change only at epoch starts.
        import engine,run_e3 as R3
        cs=R3.cell_setup(1);T=30_000
        starts={ep[0] for ep in R3.schedule('ltt_dbl',cs,T)}
        self.assertEqual(sorted(starts),[0,1000,3000,7000,15000])
        for m in ('ltt_dbl','ltt_fs_dbl'):
            sc=R3.schedule(m,cs,T)
            self.assertEqual([ep[3] for ep in sc],[int(np.ceil(engine.n_star_prop(.05,.3,1000*2**j,.05/((j+1)*(j+2)),200,.2)))
                                                  for j in range(5)])
            ref=engine.run(cs['pop'],.05,T,2,m,c=.3,K=200,delta=.05,seed=77,params=R3.RX.defaults(m,.05,.3),
                           Phi=cs['Phi'],tau_star=cs['tau_star'],record=True)
            np.testing.assert_array_equal(ref['audits'],np.full(2,float(sc[-1][3])))
            taus=np.array([t[1] for t in ref['traj']])
            for i in range(1,len(taus)):
                if 100*i not in starts:np.testing.assert_array_equal(taus[i],taus[i-1])
    def test_e3_design_table(self):
        # Test 4: section 2 tables, number by number.
        import run_e3 as R3
        rows={r['j']:r for r in R3.design_table()}
        a=dict(n_star=39054,t0=(5926,8321),kf=[1277,2656,5926,12326,27504],ku=[1793,3729,8321,17307,38620],
               df=[500,511,848,1387,2249,3632,5846,9389,15054,24108],du=[500,655,1062,1712,2750,4407,7051,11267,17991,28707],
               dn=[1652,2702,4389,7107,11481,18522,29844,48043,77278,124220])
        want={1:(.883,.268,a),4:(.801,.141,a),
              2:(.815,.104,dict(n_star=32940,t0=(4998,7018),kf=[1077,2240,4998,10396,23197],ku=[1512,3145,7018,14598,32573],
                 df=[500,500,715,1170,1897,3063,4931,7919,12697,20334],du=[500,552,896,1444,2320,3717,5947,9503,15174,24212],
                 dn=[1394,2279,3702,5994,9684,15622,25172,40521,65179,104771])),
              3:(.883,.268,dict(n_star=17502,t0=(2656,3729),kf=[573,1190,2656,5524,12326],ku=[804,1671,3729,7756,17307],
                 df=[500,500,500,622,1008,1628,2620,4208,6747,10804],du=[500,500,500,768,1233,1975,3160,5050,8063,12865],
                 dn=[741,1211,1967,3185,5146,8301,13375,21530,34632,55668]))}
        self.assertEqual(sorted(rows),[1,2,3,4])
        for j,(ts,kap,w) in want.items():
            r=rows[j]
            self.assertEqual((round(r['tau_star'],3),round(r['kappa_pool'],3)),(ts,kap))
            self.assertEqual((r['n_star'],r['n_cap'],(r['t0_fs'],r['t0_union']),r['known_fs'],r['known_union']),
                             (w['n_star'],5000,w['t0'],w['kf'],w['ku']))
            self.assertEqual((r['dbl']['ltt_fs_nh_dbl'],r['dbl']['ltt_nh_dbl']),(w['df'],w['du']))
            self.assertEqual(r['dbl']['ltt_fs_dbl'],w['dn']);self.assertEqual(r['dbl']['ltt_dbl'],w['dn'])
            self.assertEqual(r['epoch_starts'],[1000*(2**i-1) for i in range(10)])
        self.assertLess(max(r['dbl']['ltt_dbl'][-1] for r in rows.values()),R3.CERT_MAX)
    def test_e3_t0_equals_known_at_T0(self):
        # Test 5: at T = T0 the guessed-horizon and known-horizon batches coincide stream by stream.
        import run_e3 as R3
        rec=R3.run_batch(1,streams=3,horizons=(R3.T0,))['methods'];h=str(R3.T0)
        for a,b in (('ltt_fs_nh_t0','ltt_fs_nh_known'),('ltt_nh_t0','ltt_nh_known')):
            for f in R3.FIELDS:self.assertEqual(rec[a][f][h],rec[b][f][h])
    def test_e3_resume_identical(self):
        # Test 6: a run cut after three jobs and finished with --resume writes the same bytes.
        import json,os,subprocess,sys,tempfile
        from pathlib import Path
        import run_e3 as R3
        script=str(Path(__file__).with_name('run_e3.py'));env=dict(os.environ,JEV_PROCS='2')
        args=['--cells','101-102','--streams','2','--horizons','10000,30000']
        def run(out,*extra,check=True):
            return subprocess.run([sys.executable,script,'run',*args,'--out',out,*extra],env=env,capture_output=True,
                                  text=True,check=check)
        with tempfile.TemporaryDirectory() as d:
            full,part=os.path.join(d,'full'),os.path.join(d,'part')
            run(full);run(part,'--limit','3')
            self.assertEqual(len(os.listdir(os.path.join(part,'raw'))),3)
            self.assertNotEqual(run(part,check=False).returncode,0)          # no silent overwrite
            run(part,'--resume')
            names=sorted(os.listdir(os.path.join(full,'raw')))
            self.assertEqual(len(names),10);self.assertEqual(sorted(os.listdir(os.path.join(part,'raw'))),names)
            for x in names:self.assertEqual(Path(full,'raw',x).read_bytes(),Path(part,'raw',x).read_bytes())
            self.assertNotEqual(subprocess.run([sys.executable,script,'run','--cells','1','--streams','2','--out',d],
                                               env=env,capture_output=True).returncode,0)   # evaluation cells need freeze.json
            R3.R2.write_json(os.path.join(full,'engine_check.json'),dict(passed=True,rows=[]))
            Path(d,'README.md').write_text('contract\n')
            subprocess.run([sys.executable,script,'freeze','--pilot',full,'--out',d,'--code-commit','test'],env=env,check=True,
                           capture_output=True)
            fz=json.loads(Path(d,'freeze.json').read_text())
            self.assertEqual(fz['readme_sha256'],R3.R2.sha256_file(os.path.join(d,'README.md')))
            self.assertEqual(fz['config'],R3.config(200));self.assertEqual(sorted(map(int,fz['cells'])),R3.EVAL)
            data,_=R3.load_raw(full,R3.PILOT,(10_000,30_000))
            sm=R3.summarize(data,R3.PILOT,(10_000,30_000))
            self.assertEqual(sm['macros']['HzCells'],'4');self.assertIsNone(sm['predictions'])
            self.assertTrue(all(all(v.values()) for v in sm['checks']['online_cost_nondecreasing'].values()))
    def test_e3_decision_rules(self):
        # Test 7: horizon factor, unusable rule, criteria, wording branches and predictions on hand-made numbers.
        import run_e3 as R3
        Ts=(10,20)
        mk=lambda c1,c2,ok=True:{10:dict(cost=c1,usable_at_T=ok),20:dict(cost=c2,usable_at_T=True)}
        best,W=R3.horizon_factors({'a':mk(1.,4.),'b':mk(2.,2.),'c':mk(.5,1.,False)},Ts)
        self.assertEqual((best[10]['method'],best[20]['method']),('a','b'))     # c is unusable at T = 10
        self.assertEqual((W['a']['W'],W['a']['at_T']),(2.,20));self.assertTrue(W['a']['robust'])   # W = 2 counts as robust
        self.assertEqual((W['b']['W'],W['b']['at_T']),(2.,10))
        self.assertFalse(W['c']['robust']);self.assertEqual(W['c']['W'],.5)
        best,W=R3.horizon_factors({'a':mk(1.,4.1),'b':mk(2.,2.)},Ts);self.assertFalse(W['a']['robust'])
        def Wc(dbl,t0,ac,ok=True):
            w=lambda x,r,u=True:dict(W=x,robust=r,usable=u)
            return {'ltt_fs_nh_dbl':w(dbl,ok and dbl<=2,ok),'ltt_fs_nh_t0':w(t0,t0<=2),'ac2_fs':w(ac,ac<=2),
                    'ltt_nh_dbl':w(1.,True),'ltt_nh_t0':w(3.,False),'ac2':w(3.,False)}
        cr=R3.criteria({1:Wc(1.5,3.,2.5),2:Wc(1.9,2.5,1.5),3:Wc(2.5,2.,3.),4:Wc(1.2,4.,1.8)})
        self.assertEqual({k:cr['fs'][k] for k in ('dbl_robust','dbl_beats_t0','ac_robust')},
                         dict(dbl_robust=3,dbl_beats_t0=3,ac_robust=2))
        self.assertEqual((cr['fs']['dbl_W_max'],cr['fs']['t0_W_max'],cr['fs']['ac_W_max']),(2.5,4.,3.))
        self.assertEqual(R3.wording(cr['fs']),'dbl')
        self.assertEqual(R3.macros(cr)['HzDblW'],'2.5');self.assertEqual(R3.macros(cr)['HzDblRobustU'],'4')
        f=lambda a,b,c:dict(dbl_robust=a,dbl_beats_t0=b,ac_robust=c)
        self.assertEqual([R3.wording(f(*x)) for x in ((3,3,3),(3,3,2),(3,2,3),(2,4,2),(4,4,4))],
                         ['dbl+ac','dbl','ac','none','dbl+ac'])
        cr=R3.criteria({1:Wc(1.5,3.,2.5,False),2:Wc(1.9,2.5,1.5),3:Wc(2.5,2.,3.),4:Wc(1.2,4.,1.8)})
        self.assertEqual(cr['fs']['dbl_robust'],2)                           # an unusable method is never robust
        self.assertEqual(cr['fs']['dbl_beats_t0'],2)                         # nor beats t0
        self.assertEqual((cr['fs']['dbl_W_max'],cr['fs']['dbl_unusable']),(2.5,1))
        # predictions: strict majority of the four cells
        T5=R3.T_GRID
        def cell(t0_at,dbl_w):
            st={m:{T:dict(cost=1.) for T in T5} for m in R3.METHODS}
            for T in T5:st['ltt_fs_dbl'][T]['cost']=2.
            st['ltt_fs_cap'][300_000]['cost']=1.;st['ltt_fs_cap'][1_000_000]['cost']=.9
            for m in ('ltt_fs_nh_dbl','ac2_fs'):st[m][300_000]['cost']=1.;st[m][1_000_000]['cost']=.7
            w={m:dict(W=1.5,at_T=10_000) for m in R3.METHODS}
            w['ltt_fs_nh_t0']['at_T']=t0_at;w['ltt_fs_nh_dbl']['W']=dbl_w;w['ac2_fs']['W']=2.5;w['ltt_nh_dbl']['W']=1.
            return st,w
        cells={j:cell(10_000 if j<4 else 1_000_000,1.5 if j<3 else 2.5) for j in R3.EVAL}
        pr=R3.predictions({j:x[0] for j,x in cells.items()},{j:x[1] for j,x in cells.items()})
        self.assertEqual({p:(v['holds'],v['verdict']) for p,v in pr.items()},
                         {'1':(3,True),'2':(2,False),'3':(4,True),'4':(4,True),'5':(4,True),'6':(1,True)})
    def test_e3_paper(self):
        # the E3 tables regenerate from summary.json, and the section-6 table agrees with the \\Hz macros
        import json, e3_report as ER, run_e3 as R3
        from pathlib import Path
        sm=ER.load();tab=Path(ER.R.TAB)
        for name,rows in (('e3_main.tex',ER.main_rows(sm)),('e3_fs.tex',ER.rows(sm,'fs')),
                          ('e3_union.tex',ER.rows(sm,'union')),('e3_pred.tex',ER.pred_rows(sm))):
            self.assertEqual((tab/name).read_text(encoding='utf-8'),rows)
        self.assertEqual(sorted(ER.MAIN_ROLES),sorted(ER.ROLES))             # all 14 methods are in the table
        self.assertEqual(ER.MAIN_ROLES[-1],'known')
        pm=json.loads((Path(ER.OUT)/'paper_macros.json').read_text(encoding='utf-8'))['macros'];m={**sm['macros'],**pm}
        num=lambda c:float(c.replace('\\textbf{','').split('\\,')[0].rstrip('}'))
        body={r:[c.strip().rstrip('\\') for c in l.split('&')[1:]] for r,l in
              zip(ER.MAIN_ROLES,[x for x in ER.main_rows(sm).splitlines() if x!='\\midrule'])}
        fs={r:max(map(num,c[:4])) for r,c in body.items()};un={r:num(c[4]) for r,c in body.items()}
        for r,k in (('dbl','HzDblW'),('t0','HzTzW'),('ac','HzAcW'),('known','HzKnownW')):
            self.assertEqual((f'{fs[r]:.1f}',f'{un[r]:.1f}'),(m[k],m[k+'U']))
        self.assertEqual((f"{fs['dbl_nstar']:.1f}",f"{un['dbl_nstar']:.1f}"),(m['HzDblStarW'],m['HzDblStarWU']))
        self.assertEqual(f"{fs['cap']:.1f}",m['HzCapW'])
        self.assertEqual([r for r in ER.MAIN_ROLES[:-1]],sorted(ER.MAIN_ROLES[:-1],key=fs.get))
        self.assertTrue(all(fs['ac']<fs[r] and un['ac']<un[r] for r in body if r!='ac'))     # text: smallest worst case
        self.assertEqual(max(int(c.split('[')[1].split(']')[0]) for x in body.values() for c in x if '[' in c),
                         int(m['HzUnsafeMax']))
        free=[m_ for m_ in R3.METHODS if not m_.endswith('_known')]
        robust={k:sum(sm['W'][j][k]['usable'] and sm['W'][j][k]['W']<=R3.TOL for j in sm['cells']) for k in free}
        self.assertEqual(max(robust.values()),int(m['HzFreeMax']))
        self.assertEqual((robust['ac2_fs'],robust['ac2'],robust['ltt_nh_dbl']),
                         tuple(int(m[k]) for k in ('HzAcRobust','HzAcRobustU','HzDblRobustU')))
    def test_e3_reading_rules(self):
        # Test 9: gate with zero SE, edge cases of W,
        # rounding up of the W macros, and the frozen-state checks of the official run.
        import os,tempfile
        from unittest import mock
        import numpy as np
        import run_e3 as R3
        same=np.full(200,101.408)
        self.assertEqual(R3.gate_z(same,same.copy()),0.0)                   # both SE zero, equal means: pass
        self.assertIsNone(R3.gate_z(same,same+1e-6));self.assertTrue(R3.gate_stops(R3.gate_z(same,same+1e-6)))
        b=np.array([1.,3.]*100);self.assertAlmostEqual(R3.gate_z(np.full(200,2.5),b),.5/np.sqrt(b.var(ddof=1)/200))
        self.assertIsNone(R3.gate_z(np.array([np.nan,1.]),np.array([1.,2.])))
        self.assertTrue(R3.gate_stops(4.01));self.assertFalse(R3.gate_stops(-3.99))
        Ts=(10,20);mk=lambda c1,c2:{10:dict(cost=c1,usable_at_T=True),20:dict(cost=c2,usable_at_T=True)}
        with self.assertRaises(ValueError):R3.horizon_factors({'a':mk(0.,1.)},Ts)        # B > 0 is checked
        best,W=R3.horizon_factors({'a':{10:dict(cost=1.,usable_at_T=False),20:dict(cost=1.,usable_at_T=True)}},Ts)
        self.assertIsNone(best[10]);self.assertIsNone(W['a']['W']);self.assertFalse(W['a']['robust'])
        w=lambda x,u=True:dict(W=x,robust=bool(u and x is not None and x<=2),usable=u)
        def cell(dbl,t0,ac):
            return {'ltt_fs_nh_dbl':dbl,'ltt_fs_nh_t0':t0,'ac2_fs':ac,'ltt_nh_dbl':w(1.),'ltt_nh_t0':w(1.),'ac2':w(1.)}
        cr=R3.criteria({1:cell(w(3.),w(1.,False),w(None,False)),2:cell(w(1.5,False),w(4.),w(None,False)),
                        3:cell(w(2.5),w(2.),w(None,False)),4:cell(w(1.2),w(1.3),w(None,False))})['fs']
        self.assertEqual(cr['dbl_beats_t0'],2)          # cell 1: t0 unusable; cell 2: dbl unusable; cell 3: 2.5 > 2
        self.assertEqual((cr['dbl_W_max'],cr['t0_W_max'],cr['ac_W_max']),(3.,4.,None))
        self.assertEqual((cr['dbl_unusable'],cr['t0_unusable'],cr['ac_unusable']),(1,1,4))
        self.assertEqual([R3.ceil1(x) for x in (2.,2.0001,1.1,2.3,1.96,None)],['2.0','2.1','1.1','2.3','2.0','--'])
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d,'README.md'),'w').write('contract\n')
            fz=dict(code_commit='HEAD',readme_sha256=R3.R2.sha256_file(os.path.join(d,'README.md')))
            self.assertIn('README',R3.frozen_state_error(dict(fz,readme_sha256='0'),d))
            with mock.patch.object(R3.R2,'git_state',return_value=dict(head='x',experiments_dirty=True)):
                self.assertIn('uncommitted',R3.frozen_state_error(fz,d))
            with mock.patch.object(R3.R2,'git_state',return_value=None):
                self.assertIn('git',R3.frozen_state_error(fz,d))
            if R3.R2.git_state() is None:self.skipTest('the last two checks need a git checkout')
            with mock.patch.object(R3.R2,'git_state',return_value=dict(head='x',experiments_dirty=False)):
                empty_tree='4b825dc642cb6eb9a060e54bf8d69288fbee4904'
                self.assertIn('code_commit',R3.frozen_state_error(dict(fz,code_commit=empty_tree),d))
                self.assertIsNone(R3.frozen_state_error(fz,d))               # HEAD against HEAD
class ArtifactTests(unittest.TestCase):
    """The stored records of E1 to E3."""
    def test_studies_results_validate(self):
        import validate_results as V
        from pathlib import Path
        r=V.validate_studies(Path(__file__).resolve().parents[1]/'results')
        self.assertEqual([r[k]['cells'] for k in ('E2','E3')],[16,4])
        for x in r.values():self.assertTrue(all(n.endswith('.md') for n in x['absent_notes']))
    def test_studies_validation_rejects_changes(self):
        import json,tempfile
        import validate_results as V
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);(d/'a.json').write_text('1');(d/'note.md').write_text('n')
            files={n:dict(sha256=V.sha(d/n),bytes=(d/n).stat().st_size) for n in ('a.json','note.md')}
            (d/'manifest.json').write_text(json.dumps(dict(files=files)))
            self.assertEqual(V.check_manifest(d)['absent_notes'],[])
            (d/'note.md').unlink();self.assertEqual(V.check_manifest(d)['absent_notes'],['note.md'])
            (d/'b.json').write_text('2')
            with self.assertRaisesRegex(ValueError,'not in manifest'):V.check_manifest(d)
            (d/'b.json').unlink();(d/'a.json').write_text('2')
            with self.assertRaisesRegex(ValueError,'differs'):V.check_manifest(d)
            (d/'a.json').unlink()
            with self.assertRaisesRegex(ValueError,'missing'):V.check_manifest(d)
        ok=dict(cost=[1.3],short=[1.],unsafe=[0]);cost=lambda x:x['short']+.3
        V.check_streams('x',ok,1,cost)
        for bad in (dict(ok,cost=[1.2]),dict(ok,unsafe=[2]),dict(ok,short=[float('nan')]),dict(ok,cost=[1.3,1.3])):
            with self.assertRaises(ValueError):V.check_streams('x',bad,1,cost)
        V.same(dict(a=[1.,None,'s']),dict(a=[1.+1e-12,None,'s']))
        for bad in (dict(a=[1.1,None,'s']),dict(a=[1.,2.,'s']),dict(a=[1.,None]),dict(b=[1.,None,'s'])):
            with self.assertRaises(ValueError):V.same(dict(a=[1.,None,'s']),bad)
class PosthocTests(unittest.TestCase):
    """Drivers of the exploratory runs (matched_reference.py, full_weight.py, weight_rule.py) against the engine, on development pools."""
    def test_matched_reference_matches_engine(self):
        import engine as E,matched_reference as M,populations as P,run_experiments as RX
        import numpy as np
        S,T,n=5,10000,2000
        for name in ('linear','workflow'):                                    # binary and non-binary losses
            pop=RX.pop(name,.05);Phi,ts=P.truth(pop,.05);ph,binary=M.setup(name,.05)
            run=lambda m,seed,prm=None:E.run(pop,.05,T,S,m,c=.3,seed=seed,params=prm,Phi=Phi,tau_star=ts)
            for rule,extra,m,prm in (('union',False,'full',None),('fs',True,'ac_fs',dict(gamma=1e9))):
                x=M.reference(ph,.05,S,np.random.default_rng(5),(T,),extra_draw=extra)[T][rule];r=run(m,5,prm)
                np.testing.assert_array_equal(x['short'],r['short']);np.testing.assert_array_equal(x['unsafe'],r['unsafe_any'])
            v,L,b=M.R2.draw(ph,np.random.default_rng(9),(S,n))
            for cert,m in (('union','ltt'),('fs','ltt_fs')):
                k=M.certify(v,L,b,.05,cert,binary)
                np.testing.assert_allclose(T*np.maximum(ph['oracle_coverage']-ph['coverage'][k],0),run(m,9,dict(n_cal=n))['short'],atol=1e-8)
            e=E.EProc(S,200,.05,fs_k0=50);e.update(L-.05,b,np.ones((S,n),bool))
            np.testing.assert_array_equal(M.certify(v,L,b,.05,'fse',binary,chunk=2),e.best())
        self.assertEqual([M.size('nh',c,T,.05) for c,T in (('fs',100000),('fse',100000),('union',1000000))],[5926,5926,38620])
    def test_full_weight_matches_engine(self):
        import engine as E,full_weight as F,populations as P,run_experiments as RX
        import numpy as np
        self.assertEqual(sorted(F.CELLS),[1,2,3,4,5,6,7,8,9,10,14,16])         # no cell of E3
        cell=('linear',.05,1.);S,T=5,10000;pop=RX.pop(*cell[:2]);Phi,ts=P.truth(pop,cell[1])
        for fam,m in (('fs','ac_fs'),('union','ac')):
            job=lambda s,a:F.run_job(101,s,fam,a,cell=cell,S=S,horizon=T,seed=5)[0]
            x=job('base','ipw')['streams']
            r=E.run(pop,cell[1],T,S,m,c=1.,seed=5,params=dict(gamma=RX.gamma_star(cell[1],1.)),Phi=Phi,tau_star=ts,record=True)
            np.testing.assert_allclose(x['cost'],r['cost'],atol=1e-8);np.testing.assert_array_equal(x['labels'],r['audits'])
            tau=np.array([y for _,y in r['traj']]);first=[next((100*(i+1) for i in range(len(tau)) if tau[i,s]>0),T) for s in range(S)]
            self.assertEqual(x['first'],first)
            for a in F.ARMS:self.assertEqual(F.params('plus',fam,a,.03,.3)['gamma'],F.params('plus',fam,'avg',.03,.3)['gamma'])
        import run_adaptive as RA                                             # "avg" in the setting "plus" is AC+ under P1
        for fam,m in (('fs','ac2_fs'),('union','ac2')):self.assertEqual(F.params('plus',fam,'avg',.03,1.),RA.params_for(m,.03,1.)[1])
    def test_weight_rule_matches_engine(self):
        import engine as E,full_weight as F,populations as P,run_experiments as RX,weight_rule as W
        import numpy as np
        S,T=4,6000
        for cell in (('linear',.05,1.),('workflow',.05,1.)):                  # binary and non-binary losses
            pop=RX.pop(*cell[:2]);Phi,ts=P.truth(pop,cell[1])
            for setting in F.SETTINGS:
                for fam in F.FAMILIES:
                    x={a:W.run_job(101,setting,fam,a,cell=cell,S=S,horizon=T,seed=5)[0]['streams'] for a in W.ARMS}
                    eng=lambda w:E.run2(pop,cell[1],T,S,'ac2_fs' if fam=='fs' else 'ac2',c=1.,seed=5,Phi=Phi,tau_star=ts,record=True,
                                        params={**F.params(setting,fam,'ipw',*cell[1:]),'wmode':w})
                    for a,w in (('q','q'),('plus','mix')):
                        r=eng(w);np.testing.assert_array_equal(x[a]['cost'],r['cost']);np.testing.assert_array_equal(x[a]['labels'],r['audits'])
                    # with weight 1 while everything is deferred, the first certificate is that of full weight alone
                    tau=np.array([y for _,y in eng('one')['traj']]);first=[next((100*(i+1) for i in range(len(tau)) if tau[i,s]>0),T) for s in range(S)]
                    self.assertEqual(x['min']['first'],first);self.assertEqual(x['plusmin']['first'],first)
        self.assertIs(E.EProc2,W.ENGINE_EPROC);self.assertEqual(F.STUDY,12)   # the engine and full_weight.py are left as they were
    def test_weight_rule_by_hand(self):
        # rule "min" with dyadic bets and the union test, from the formulas of section 6.1, one item at a time
        import engine as E,full_weight as F,populations as P,run_experiments as RX,weight_rule as W
        import numpy as np
        eps,c,S,T,K,B=.05,1.,2,6000,200,100
        pop=RX.pop('linear',eps);Phi,ts=P.truth(pop,eps);ph=E._phase_setup(pop,eps,K,Phi,ts)
        x=W.run_job(101,'base','union','min',cell=('linear',eps,c),S=S,horizon=T,seed=5)[0]['streams']
        rng=np.random.default_rng(5);g=RX.gamma_star(eps,c);lam=.5**np.arange(1,21);grid=np.arange(K+1)/K
        W1=np.ones((S,K+1,20));cert=np.zeros((S,K+1),bool);k=np.zeros(S,int);short=np.zeros(S);labels=np.zeros(S)
        for t0 in range(0,T,B):
            i=rng.integers(0,len(pop['v']),(S,B));v=pop['v'][i];L=(rng.random((S,B))<pop['r'][i])*1. if 'r' in pop else pop['L'][i];u=rng.random((S,B))
            q=min(1.,g*(t0+1)**(-1/3))
            for s in range(S):
                short[s]+=B*max(ph['oracle_coverage']-ph['coverage'][k[s]],0);w=1. if k[s]==0 else q
                for b in range(B):
                    auto=v[s,b]<=grid[k[s]];seen=not auto or u[s,b]<q;labels[s]+=auto and seen
                    if seen:W1[s]*=1-np.outer(v[s,b]<=grid,lam)*w*(L[s,b]-eps)/(q if auto else 1.)
                cert[s]|=W1[s].mean(1)>=K/.05;k[s]=max([0,*np.flatnonzero(cert[s])])
        self.assertTrue((k>0).all() and (labels>0).all())
        np.testing.assert_array_equal(x['k'],k);np.testing.assert_array_equal(x['labels'],labels);np.testing.assert_allclose(x['short'],short,atol=1e-6)
    def test_summaries_and_macros_are_current(self):
        # each summary, table and macro of the exploratory runs is recomputed from the stored records
        import contextlib,io,full_weight as F,label_price as LP,matched_reference as M,pilot_free as PF,adaptive_policy as AP,hard_pools as HP,guess_slope as GS,posthoc_e2e3 as H,render_macros as RR,runnable_rules as RN,weight_rule as W
        from pathlib import Path
        for mod in (H,M,F,W,PF,LP,AP,HP,GS,RN):
            out=io.StringIO()
            with contextlib.redirect_stdout(out):mod.cmd_check(None)
            self.assertIn('PASS',out.getvalue())
        tex=(Path(__file__).resolve().parents[1]/'results'/'macros_studies.tex').read_text(encoding='utf-8')
        vals=RR.after_values();new,done=RR.render(tex,vals)
        self.assertEqual((new,sorted(done)),(tex,sorted(vals)))
        self.assertEqual({k[:2] for k in vals},{'Ph','Fr','Fw','Wr','Pf','Lp','Ap','Lh','Gs','Rr','Lk','Pl','Pe','Ps','Px','Mp','Bt','Cp'})
        # what the appendix says in words about the batches without a pilot
        pf=PF.R2.read_json(Path(PF.OUT)/'summary.json')
        self.assertEqual(sorted(pf['fixed_misses']['fs']),['13','14','15','16'])
        self.assertEqual(pf['interval_contains_tol'],{'fs':[],'union':[]})
class LabelPriceTests(unittest.TestCase):
    """label_price.py on development pools: thresholds against the engine, audits against a computation item by item."""
    S,T,EPS=3,12000,.05
    def draws(self,K):
        import label_price as LP
        import numpy as np
        ph=LP.setup(91,K)[0];rng,aud=np.random.default_rng([LP.SEED,91,0,0]),np.random.default_rng([LP.SEED,91,0,1])
        parts=[(LP.R2.draw(ph,rng,(self.S,100)),aud.random((self.S,100))) for _ in range(self.T//100)]
        v,L,b=(np.concatenate([p[0][i] for p in parts],1) for i in range(3))
        return LP,ph,v,L,b,np.concatenate([p[1] for p in parts],1)
    def test_label_price_matches_engine(self):
        import engine as E,run_experiments as RX
        import numpy as np
        S,T,eps=self.S,self.T,self.EPS
        for K in (200,2000):
            LP,ph,v,L,b,_=self.draws(K);x=LP.simulate(91,0,S=S,grids=(K,),horizons=(T,),rhos=())['grids'][K];gap=np.maximum(ph['oracle_coverage']-ph['coverage'],0)
            see=np.ones((S,100),bool)
            for m,k0 in (('U',None),('F',K//4)):
                ep=E.EProc(S,K,.05,fs_k0=k0);k=np.zeros(S,int);short=np.zeros(S)
                for t in range(0,T,100):short+=100*gap[k];ep.update(L[:,t:t+100]-eps,b[:,t:t+100],see);k=ep.best()
                self.assertTrue((k>0).all());np.testing.assert_allclose(x['online'][T][m]['short'],short,atol=1e-6)
            short,k=np.zeros(S),np.zeros(S,int)                              # binomial reference: looks at 500, 1000, 2000, ...
            for t in range(0,T,100):
                short+=100*gap[k];i=np.log2((t+100)/500)
                if i>=0 and i==int(i):k=np.maximum(k,E.ltt_fs_threshold(v[:,:t+100],L[:,:t+100],eps,K,.05/((i+1)*(i+2)),K//4,True))
            np.testing.assert_allclose(x['online'][T]['B']['short'],short,atol=1e-6)
            for i,n in enumerate(LP.sizes(T)):
                one=np.ones((S,n),bool);u=E.EProc(S,K,.05);u.update(L[:,:n]-eps,b[:,:n],one);f=E.EProc(S,K,.05,fs_k0=K//4);f.update(L[:,:n]-eps,b[:,:n],one)
                for m,k in (('U',u.best()),('F',f.best()),('B',E.ltt_fs_threshold(v[:,:n],L[:,:n],eps,K,.05,K//4,True))):
                    np.testing.assert_array_equal(x['batch'][m][i],k)
            if K==200:
                pop=RX.pop('linear',eps);Phi,ts=RX.P.truth(pop,eps)
                r=E.run(pop,eps,T,S,'full',seed=[LP.SEED,91,0,0],Phi=Phi,tau_star=ts)
                np.testing.assert_allclose(x['online'][T]['U']['short'],r['short'],atol=1e-6)
    def test_label_price_audits_by_hand(self):
        import numpy as np
        S,T,K,eps=self.S,self.T,200,self.EPS
        LP,ph,v,L,b,u=self.draws(K);x=LP.simulate(91,0,S=S,grids=(K,),horizons=(T,),rhos=(.05,.4))['grids'][K]['online'][T]
        gap=np.maximum(ph['oracle_coverage']-ph['coverage'],0);grid=np.arange(K+1)/K;lam=.5**np.arange(1,21)
        for name,rho in (('rho0.4',.4),('onebet',.05)):
            for s in range(S):
                k=audits=short=0;cert=np.zeros(K+1,bool);W=np.ones((K+1,20));w,d1,d2=np.ones(K+1),np.zeros(K+1),np.zeros(K+1)
                for t in range(0,T,100):
                    pi=.7 if name=='onebet' and t<200 else rho;bet=np.clip(d1/(d2+1),0,.9/max(eps,1/pi-eps));short+=100*gap[k];now=k
                    for i in range(t,t+100):
                        auto=v[s,i]<=grid[now];seen=not auto or u[s,i]<pi;audits+=auto and seen
                        D=(v[s,i]<=grid)*(eps-(L[s,i]/(pi if auto else 1.) if seen else 0.))
                        if name=='onebet':w*=1+bet*D;d1+=D;d2+=D*D
                        else:W*=1+np.outer(D,lam*rho)
                    cert|=(w if name=='onebet' else W.mean(1))>=20;seq=cert[50:];k=0 if not seq[0] else 50+(len(seq) if seq.all() else int(np.argmin(seq)))-1
                self.assertAlmostEqual(x[name]['short'][s],short,places=5);self.assertEqual(x[name]['audits'][s],audits)
            self.assertGreater(x[name]['audits'].sum(),0)
    def test_label_price_analysis(self):
        # sizes and rates come from the first half of the streams, every number from the other half, fee and coverage add up
        import json,label_price as LP
        import numpy as np
        hz,K=(10000,20000),200
        recs=[json.loads(json.dumps(LP.record(91,h,grids=(K,),horizons=hz,rhos=(.05,.4)))) for h in (0,1)]
        an=LP.analyse_pool(91,recs,K,reps=300);ph=LP.setup(91,K)[0];gap=np.maximum(ph['oracle_coverage']-ph['coverage'],0)
        g=[r['grids'][str(K)] for r in recs];ns=recs[0]['sizes'];T,c=20000,.3
        for p,m in (('U','U'),('F','F'),('B','B')):
            cost=np.array([c*n+T*gap[np.concatenate([np.asarray(x['batch'][m][i]) for x in g])] for i,n in enumerate(ns) if n<=T//2])
            i=int(np.argmin(cost[:,:50].mean(1)));ref=np.array(g[1]['online'][str(T)][m]['short']);r=an['cells'][f'91|0.3|{T}|{p}']
            self.assertEqual(r['n'],ns[i]);self.assertAlmostEqual(r['ratio'],cost[i,50:].mean()/ref.mean(),places=9)
            self.assertAlmostEqual(r['fee'],c*ns[i]/ref.mean(),places=9);self.assertAlmostEqual(r['fee']+r['cov'],r['ratio'],places=9)
            self.assertTrue(r['ci'][0]<r['ratio']<r['ci'][1])
            two=[an['cells'][f'91|0.3|{t}|{p}']['ratio'] for t in hz]
            self.assertAlmostEqual(an['slopes'][f'91|0.3|{p}']['ratio']['value'],np.log(two[1]/two[0])/np.log(2),places=9)
        tot=lambda x,m:np.array(x['online'][str(T)][m]['short'])+c*np.array(x['online'][str(T)][m]['audits'])
        m=min(('rho0.05','rho0.4'),key=lambda m:tot(g[0],m).mean());r=an['cells'][f'91|0.3|{T}|rate']
        self.assertEqual(r['rate'],m);self.assertAlmostEqual(r['ratio'],tot(g[1],m).mean()/np.mean(g[1]['online'][str(T)]['F']['short']),places=9)
        self.assertNotIn((6,.3),LP.CELLS);self.assertNotIn((6,1.),LP.CELLS)   # two cells of E3
        self.assertEqual((len(LP.CELLS),len(LP.MAIN)),(16,13))
        ci=lambda lo,hi:dict(ci=[lo,hi]);full={f'{j}|{c:g}|{T}|{p}':ci(1.1,2.) for j,c in LP.MAIN for T in LP.T_GRID for p in 'UF'}
        sl={f'{j}|{c:g}|{p}':dict(ratio=ci(.05,.2)) for j,c in LP.MAIN for p in 'UF'};v=LP.verdict(dict(cells=full,slopes=sl))
        self.assertEqual((v['comparisons'],v['price'],v['price_from'],v['growth'],v['rising']),(26,'everywhere',100000,'everywhere',26))
        full['1|0.1|100000|F']=ci(.9,1.2);sl['2|1|U']=dict(ratio=ci(-.2,-.1));v=LP.verdict(dict(cells=full,slopes=sl))
        self.assertEqual((v['price'],v['price_from'],v['growth'],v['rising'],v['falling']),('from a horizon',300000,'not everywhere',25,1))
        full['1|0.1|3000000|F']=ci(.9,1.2);self.assertEqual(LP.verdict(dict(cells=full,slopes=sl))['price'],'not everywhere')
    def test_label_price_wording(self):
        # what appendix C.10 says in words, on the stored summary
        import label_price as LP
        S=LP.R2.read_json(LP.os.path.join(LP.OUT,'summary.json'));main=LP.MAIN;ends=[str(T) for T in LP.ENDS]
        for K in ('2000','200'):self.assertEqual((S['verdict'][K]['price'],S['verdict'][K]['growth']),('everywhere','everywhere'))
        cells=S['grids']['2000']['cells'];at=lambda j,c,T,p:cells[f'{j}|{c:g}|{T}|{p}']
        self.assertFalse([1 for j,c in main for T in LP.T_GRID for p in 'UF' if at(j,c,T,p)['edge']])
        self.assertEqual([(j,c) for j,c in main if at(j,c,LP.T_GRID[0],'best')['ci'][1]<1],[(5,.1),(6,.1)])
        self.assertTrue(all(at(j,c,T,'best')['ci'][0]>1 for j,c in main for T in LP.T_GRID[1:]))
        self.assertTrue(all(at(j,c,T,p)['cost']>at(j,c,T,'F')['cost'] for j,c in main for T in ends for p in ('rate05','rate','onebet')))
        self.assertEqual([d for d,x in S['predictions'].items() if not x['held']],['D2'])
        top=max(x[q] for a in S['grids'].values() for x in a['cells'].values() for q in ('unsafe','ref_unsafe'))
        self.assertEqual({(q.split('|')[0],x.get('test')) for a in S['grids'].values() for q,x in a['cells'].items() if x['unsafe']==top},{('3','B')})
        self.assertLess(max(x['ref_unsafe'] for a in S['grids'].values() for x in a['cells'].values()),top)
class AdaptivePolicyTests(unittest.TestCase):
    """alg:restart (adaptive_policy.py) against a round-by-round version written from the pseudocode."""
    def test_policy_by_hand(self):
        import math,adaptive_policy as A
        S,T,c=3,2**12-2,.3;pop=A.Population(91);eps=pop.eps
        idx,loss,unif=(x[:,:T] for x in next(A.stream(91,0,pop,S,5000)))
        for kind in ('thm7','fo'):
            p=A.Policy(pop,kind,c,S);p.advance(idx[:,:1700],loss[:,:1700],unif[:,:1700]);p.advance(idx[:,1700:],loss[:,1700:],unif[:,1700:])
            for s in range(S):
                tau,kh,t,aud,short=0.,.5,0,0,0.
                for j in range(11):
                    H,K,J,lev,lb=A.epoch(j,eps);root=4.5*math.sqrt(eps*lb) if kind=='thm7' else math.sqrt(lev*eps/3)
                    gam=(root/(c*kh))**(2/3);grid=np.arange(K+1)/K;M=np.ones((J,K+1));Z=np.zeros(K+1);Q=0.
                    for n in range(H):
                        q=min(1,gam*(n//100*100+1)**(-1/3));v=pop.v[idx[s,t]];auto=tau>0 and v<=tau
                        w=1. if kind=='fo' and tau==0 else q;seen=not auto or unif[s,t]<q
                        z=(loss[s,t]-eps)*(1. if auto else w) if seen else 0.
                        short+=max(pop.best-pop.coverage(tau),0);aud+=auto and seen;Q+=w;Z+=z*(v<=grid)
                        M*=1-(.5**np.arange(1,J+1))[:,None]*z*(v<=grid);t+=1
                        if (n+1)%100==0 or n+1==H:tau=max([tau]+list(grid[np.log(M.mean(0))>=lev]))
                    g=7*math.sqrt(eps*lb/Q)+13*lb/Q if kind=='thm7' else math.sqrt(2*eps*lev/Q)
                    up=grid[Z<=1e-9].max();lo=max([0.]+list(grid[Z<=1e-9-g*Q]));kh=min(max(g/(up-lo+1/K),1/(j+2)**2),.5)
                self.assertEqual((aud,p.j),(p.audits[s],11));self.assertAlmostEqual(tau,p.tau[s],places=12)
                self.assertAlmostEqual(short,p.short[s],places=6);self.assertAlmostEqual(kh,p.kh[s],places=9)
    def test_policy_streams_are_those_of_the_references(self):
        import adaptive_policy as A,label_price as LP
        old=LP.SEED;LP.SEED=A.SEED
        try:x=LP.simulate(91,3,S=4,grids=(200,),horizons=(5000,),rhos=())
        finally:LP.SEED=old
        pop=A.Population(91);idx,loss,_=next(A.stream(91,3,pop,4,5000));n=x['sizes'][-1]
        C=LP.Counts(4,200,2);b=pop.cell(200)[idx[:,:n]]
        for part in (0,1):
            r,i=np.nonzero(loss[:,:n]==part);C.add(part,r,b[r,i])
        np.testing.assert_array_equal(LP.one_look(C,pop.eps)[0]['U'],x['grids'][200]['batch']['U'][-1])
    def test_growth_instances(self):
        import adaptive_policy as A
        x=A.growth(1,S=4,t_max=200000,K=400);v=(np.arange(1,401)-.5)/400;g,s=A.SHAPES[1]
        r=np.where(v<=.25,.05+s*g*.1,np.where(v<=.5,.1,.3));k=round(x['tau_star']*400)
        self.assertAlmostEqual(np.sum(r[:k]-.1)/400,.2*(k/400-x['tau_star']),places=9)
        self.assertEqual(len(x['k']),len(x['looks']));self.assertTrue(.5<np.max(x['k'][-1])/400<=x['tau_star'])
class HardPoolsTests(unittest.TestCase):
    """hard_pools.py: the coin in place of the loss 1/2 leaves the population quantities alone, and nothing stays registered."""
    def test_coin_keeps_the_population(self):
        import hard_pools as HP,label_price as LP,run_experiments as RX
        before=(dict(LP.POOLS),dict(LP.PRICES))
        with HP.registered():
            a,b=RX.pop("workflow"),RX.pop("workflow_coin");fa,ta=RX.P.truth(a,.05);fb,tb=RX.P.truth(b,.05);g=np.arange(2001)/2000
            np.testing.assert_array_equal(fa(g),fb(g));self.assertEqual(ta,tb)
            self.assertEqual(sorted(set(a["L"])),[0.,.5,1.]);self.assertEqual(LP.setup(8,200)[1:3],(.05,float(ta)))
            x=LP.simulate(8,99,S=2,grids=(200,),horizons=(2000,),rhos=());self.assertEqual(np.shape(x["grids"][200]["batch"]["U"]),(9,2))
        self.assertEqual((LP.POOLS,LP.PRICES),before)
class GuessSlopeTests(unittest.TestCase):
    """guess_slope.py: the fast code follows the policy of adaptive_policy.py, and the scale is the one stated in the appendix."""
    def test_same_path_as_the_policy(self):
        import adaptive_policy as AP,guess_slope as GS
        old=AP.SEED
        try:x=GS.same_path(S=3,horizon=60000)
        finally:AP.SEED=old
        self.assertEqual(x,dict(audits=True,unsafe=True,short=True,threshold=True,moved=True))
    def test_scale(self):
        import guess_slope as GS,math
        for eps,c,k in ((.03,.1,.2),(.05,1.,.01)):
            self.assertAlmostEqual(GS.scale(eps,c,k),(math.sqrt(eps*math.log(2000/.05)/3)/(c*k))**(2/3),places=9)
class RunnableRulesTests(unittest.TestCase):
    """runnable_rules.py against the definitions, item by item, on a small grid."""
    def test_words_about_the_cells(self):
        # the body names two rules, the abstract says cheapest of all rules without T, and one pool and one cell are named
        import runnable_rules as RR
        s=RR.R2.read_json(RR.os.path.join(RR.OUT,'summary.json'));z=s['cells'];main=[f'{j}|{c:g}' for j,c in RR.MAIN]
        for q,T in zip('ABCD',RR.T_GRID):
            two=[k for k in main if all(z[k][str(T)][m]['per_fixed']['ratio']>1 for m in ('run_U','start_F'))]
            every=[k for k in main if all(z[k][str(T)][m]['per_fixed']['ratio']>1 for m in (*RR.RUNS,'bpac'))]
            self.assertEqual(two,every);self.assertEqual(len(two),s['macros']['RrFixBoth'+q])
        self.assertEqual(max(main,key=lambda k:z[k]['3000000']['fixed']['per_best']['ratio']),'7|0.1')
        self.assertEqual([k for k in main if z[k]['1000000']['nh2']['per_best']['ratio']>1.25],['7|1'])
        self.assertLess(max(z[k]['3000000']['nh2']['per_best']['ratio'] for k in main),1.25)
        self.assertEqual(s['verdict'],dict(b=True,c=False,e=False))
        # a larger batch, looked at after the run, beats every audit rule in every cell, and the best batch does so at every horizon
        audits=(*RR.RUNS,'bpac');n=len(RR.CELLS)
        self.assertEqual((s['macros']['RrLaterWonC'],s['macros']['RrLaterWonD'],s['macros']['RrAll']),(n,n,n))
        for x in z.values():
            for T in map(str,RR.T_GRID):self.assertGreater(min(x[T][m]['per_best']['ratio'] for m in audits),1)
            for T in ('1000000','3000000'):self.assertLess(x[T]['later']['points'],min(x[T][m]['points'] for m in audits))
            self.assertLess(x['3000000']['later']['points'],x['3000000']['fixed']['points'])
        # the batch that knows T, counted after the run
        self.assertEqual([sum(z[k][str(T)]['nh2']['points']<min(z[k][str(T)][m]['points'] for m in audits) for k in main) for T in RR.T_GRID],[s['macros']['RrNhWon'+q] for q in 'ABCD'])
        # no other stored size does this at both horizons, and the two next to it miss one cell each
        miss=lambda n:sum(x[T]['sizes'][n]*x[T]['best']['points']>=min(x[T][m]['points'] for m in audits) for x in z.values() for T in ('1000000','3000000'))
        names=list(z['1|0.1']['1000000']['sizes']);at=names.index('19000')
        self.assertEqual([n for n in names if miss(n)==0],['19000']);self.assertEqual([miss(names[at-1]),miss(names[at+1])],[1,1])
        h=s['all_horizons'];self.assertEqual({f"{h[m]['median']:.1f}" for m in ('start_F','size')},{s['macros']['RrAllMedLo']})
        self.assertEqual(f"{h['t0']['median']:.1f}",s['macros']['RrAllMedHi'])
        hard=max(((x[t]['nh2']['per_best']['ratio'],k) for k,x in z.items() for t in map(str,RR.T_GRID)))
        self.assertEqual((f'{hard[0]:.1f}',hard[1]),(s['macros']['RrNhMBHi'],'7|1'))
    def pop(self):
        import types
        import numpy as np
        r=lambda x:.4*np.asarray(x,float)**3
        return types.SimpleNamespace(eps=.1,best=1.,coverage=lambda x:x,Phi=lambda x:.1*np.asarray(x,float)**4-.1*np.asarray(x,float),risk=r)
    def naive(self,pop,gamma,fs,level,cell,loss,unif,k,first):
        import math
        import numpy as np
        J,B,k0=20,100,k//4
        need=math.log((1 if fs else k)/level);lam=.5**np.arange(1,J+1);logw=np.zeros((J,k+1));cert=set();base=0;tau=0;audits=0;path=[]
        if first is not None:
            c0,y0,base=first;tau=base
            for v,y in zip(c0,y0):logw[:,v:]+=np.log(1-lam*(y-pop.eps))[:,None]
        def climb():
            nonlocal tau
            w=np.exp(logw).mean(0)
            for i in range(1,k+1):
                if w[i]>=math.exp(need):cert.add(i)
            if fs:
                i=k0
                while i<=k and (i in cert or i<=base):i+=1
                tau=max(tau,i-1 if i>k0 else 0)
            else:tau=max([tau]+list(cert))
        climb()
        for t in range(len(cell)):
            if t%B==0:q=min(1,gamma*(t+1)**(-1/3))
            path.append(tau)
            v,y=cell[t],loss[t]
            if tau and v<=tau:
                seen,pi,w=unif[t]<q,q,q;audits+=seen
            else:seen,pi,w=True,1,(q if tau else 1)
            if seen:logw[:,v:]+=np.log(1-lam*w*(y-pop.eps)/pi)[:,None]
            if t%B==B-1:climb()
        return audits,path,tau
    def test_item_by_item(self):
        import numpy as np,runnable_rules as RR
        pop,k,S,T=self.pop(),40,3,3000;rng=np.random.default_rng(5);x=rng.random((S,T));cell=np.ceil(x*k).astype(int);loss=(rng.random((S,T))<pop.risk(x)).astype(float);unif=rng.random((S,T))
        x0=rng.random((S,400));c0=np.ceil(x0*k).astype(int);y0=(rng.random((S,400))<pop.risk(x0)).astype(float)
        counts=np.stack([np.stack([np.bincount(c0[s][y0[s]==y],minlength=k+1) for s in range(S)]) for y in (0,1)]).astype(float)
        base=RR.binomial(counts,pop.eps,.025,k);gamma=np.array([.8,2.,5.]);moved=0
        for fs in (False,True):
            for start in (False,True):
                r=RR.Run(pop,gamma,S,fs,.05,(counts,base) if start else None,k);ks=[]
                for t in range(0,T,50):
                    r.advance(cell[:,t:t+50],loss[:,t:t+50],unif[:,t:t+50]);ks.append(r.k.copy())
                for s in range(S):
                    audits,path,last=self.naive(pop,gamma[s],fs,.05,cell[s],loss[s],unif[s],k,(c0[s],y0[s],base[s]) if start else None)
                    self.assertEqual(audits,r.audits[s]);self.assertEqual(last,r.k[s]);self.assertAlmostEqual(sum(1-p/k for p in path),r.short[s],places=6);moved+=last>0
        self.assertGreater(moved,8)
    def test_first_threshold(self):
        import numpy as np,runnable_rules as RR
        from scipy.stats import binom
        rng=np.random.default_rng(3);x=rng.random((4,600));y=(rng.random(x.shape)<.1*x**2).astype(float);c=np.ceil(x*40).astype(int)
        counts=np.stack([np.stack([np.bincount(c[s][y[s]==z],minlength=41) for s in range(4)]) for z in (0,1)])
        for s,got in enumerate(RR.binomial(counts,.05,.025,40)):
            i=10
            while i<=40 and binom.cdf(y[s][c[s]<=i].sum(),(c[s]<=i).sum(),.05)<=.025:i+=1
            self.assertEqual(got,i-1 if i>10 else 0)
class MainTable(unittest.TestCase):
    """main_table.py: Table 1 holds what the stored summaries say, and its cells are the cells of both sources."""
    def test_rows(self):
        import main_table as MT
        self.assertEqual(len(MT.CELLS),17)
        for name,rows in MT.build().items():
            with open(MT.os.path.join(MT.RES,"tables",name+".tex"),encoding="utf-8") as f:self.assertEqual(f.read(),MT.text(rows))
        self.assertEqual(set(MT.CELLS),{c for c in MT.load("runnable-rules-20261223")["cells"] if int(c.split("|")[0])<11})
class AverageSafety(unittest.TestCase):
    """Constants and inequalities of thm:average (Appendix B.11), on random parameters."""
    def test_accept_with_tolerance(self):
        # Phi(a)<=alpha gives C(a)<=tau*+alpha/kappa-m(a) for rules with mass x, y, z on the three blocks of the pair
        r=np.random.default_rng(24);n=200000;eps=r.uniform(.01,.5,n);kap=r.uniform(eps/2,1-eps);D=r.uniform(0,eps/4);al=r.uniform(0,D/2)
        x,y=r.uniform(0,.25,(2,n))
        for sign in (1,-1):
            z=np.minimum(.5,((eps/2-sign*D)*x+al)/kap)*r.uniform(.9,1,n);tau=.5+(eps/8-sign*D/4)/kap
            self.assertLessEqual((x+y+z-(tau+al/kap-(.25-x))).max(),1e-12)
    def test_constants(self):
        r=np.random.default_rng(25);n=200000;eps=r.uniform(.005,.5,n);kap=r.uniform(eps/2,1-eps);c=r.uniform(.01,1,n)
        delta=10**r.uniform(-6,np.log10(1/16),n);l=np.log(1/(4*delta));T=3*c*kap*l/eps**2*10**r.uniform(0,5,n)
        D=(3*c*eps*kap*l/(64*T))**(1/3);m=3*eps*l/(128*D**2)
        self.assertLessEqual((D/eps).max(),.25+1e-9);self.assertGreater(m.min(),1);self.assertLess(np.abs(c*m*2*kap/(T*D)-1).max(),1e-9)
        self.assertGreater((D/4/(c*eps*kap*l/T)**(1/3)).min(),.09)
        self.assertGreater((T*D/(32*kap)/((c*eps*l)**(1/3)*kap**(-2/3)*T**(2/3))).min(),1/90)
        self.assertLess(((m+1)*32*D**2/(3*eps)/(l/2)).max(),1)
        self.assertGreater(1-1/8-1/16-1/8,.5)
    def test_batch_size(self):
        for al in (.003,.05,.4,1.):
            for d in (1e-6,.05):
                K=int(np.ceil(4/al));n=int(np.ceil(8/al**2*np.log(2*K/d)));self.assertLessEqual(2*K*np.exp(-n*al**2/8),d*(1+1e-9))
class ScoreSafety(unittest.TestCase):
    """prop:score (Appendix B.11): constants of both parts, and the policy of part (a) on one risk curve."""
    def test_lower_bound(self):
        r=np.random.default_rng(26);n=200000;eps=r.uniform(.005,.5,n);kap=eps*r.uniform(.001,1,n);T=eps/kap**2*10**r.uniform(0,6,n);c=10**r.uniform(-4,2,n);ce=np.minimum(c,1)
        h=(ce*eps/(160*kap**2*T))**(1/3);a=eps-kap*h;b=eps+kap*h
        self.assertLess(h.max(),.5);self.assertLessEqual(((2*h+h/(2*c))*T*(a*np.log(a/b)+(1-a)*np.log((1-a)/(1-b)))).max(),.25)
        self.assertGreater(2*(.5*np.exp(-.25)-.125),.5);self.assertGreater((.5*h*T/((ce*eps/kap**2)**(1/3)*T**(2/3))).min(),1/11)
    def test_sums(self):
        j=np.arange(200.);self.assertLessEqual((2**(j/3)*4**-(j+1)).sum(),1);self.assertLess(8*.5**(2/3)/(1-2**(-2/3)),14)
        self.assertLess((2**(j[:60]+1)*2**(j[:60]/3)*np.exp(-2**(2*j[:60]/3)/8)).sum(),300)
    def test_policy(self):
        r=np.random.default_rng(27);eps,kap,lim,delta=.3,.4,.6,.05
        for _ in range(10):
            tau=cost=0.;T=2**17
            for j in range(17):
                n=2**j;self.assertLessEqual(tau,lim);cost+=(lim-tau)*n;v=r.random(n);L=r.random(n)<eps+kap*(v-lim)
                h=2**(-j/3);l=np.log(4**(j+1)/delta);new=tau
                for i in range(int((1-tau)/h+1e-9)):
                    m=(v>tau+i*h)&(v<=tau+(i+1)*h)
                    if m.any() and L[m].mean()+(l/(2*m.sum()))**.5<=eps:new=tau+i*h
                tau=new
            self.assertLess(cost,14/kap*np.log(T**2/delta)**.5*T**(2/3));self.assertGreater(tau,.2)
from test_link_control import LinkControlTest
from test_plan_policy import PlanPolicyTest
from test_proved_plan import EqualPilot,PlanExample,PlanSmall,ProvedScale
if __name__=='__main__':unittest.main()
