"""Exploratory robustness checks. Read-only. No fitting."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd, json,os
from pathlib import Path
root=Path(os.environ.get('PROJECT_OUTPUTS', Path(__file__).resolve().parents[2] / 'outputs'))
v=root/'v11_5'
sp=json.loads((v/'00_lock/supplementary_hypothesis_S1.json').read_text(encoding='utf-8-sig'))
tasks=sp['completeness_control_tasks'];names=sp['models']
z=np.load(v/'C_deploy/deploy_input.npz');zf=np.load(v/'C_deploy/deploy_extra_fixed_and_vis.npz')
o4=np.load(root/'v11_4/C_budget/c2_deploy_test_correctness.npz')
cl=np.load(root/'v11_6/C_external/input.npz')
def get(t):
 if t=='CLINC150': 
  j=list(cl['names']);assert set(j)==set(names);ii=[j.index(k) for k in names]
  return cl['x'][...,ii]*100,cl['correct'][:,:,ii,:],None
 ac=[]
 for e in range(24):
  data=np.load(v/'B_dev/checkpoints'/f'{t}_ep{e:02d}.npz')
  ac.append(data['acc']);np.testing.assert_allclose(data['acc'],data['corr_cnt']/data['n_val'][:,None,None])
 x=np.stack(ac)
 if t in tasks:
  j=tasks.index(t)
  y=np.stack([zf['y_fixed_'+str(j)],z['y'+str(j)]],1)
 else: y=np.stack([zf['vis_fixed'],zf['vis_tune']],1)
 y4=np.stack([o4[t+'__U_fixed'],o4[t+'__U_tune']],1)
 return x*100,y,y4
alltask=tasks+['CIFAR100coarse','CLINC150']
def wins(s):
 h=np.isclose(s,s.max(-1,keepdims=True),rtol=0,atol=1e-9)
 return h/h.sum(-1,keepdims=True)

out=Path(__file__).resolve().parent
a=pd.read_csv(out/'timeline.csv')
r=pd.read_csv(out/'relative_gain_420.csv')
r['flag']=r.lo_all10*r.hi_all10>0
r['floor1']=r.flag & (r[['lo_all10','hi_all10']].abs().min(axis=1)>1)
unit=pd.read_csv(out/'centered.csv').query('unit==True').encoder.unique()
r['unit_pair']=r.modelA.isin(unit)&r.modelB.isin(unit)
r['both_calibrated']=r.unit_pair&r.flag
r['checksame']=r.flag&(r.older*r.relative_gain>0)
r['mean_change']=r.relative_gain.abs()
r['robust1']=r.checksame&(r.older.abs()>1)
r.groupby('task')[['flag','floor1','unit_pair','both_calibrated','checksame','robust1']].sum().to_csv(out/'family_counts.csv')
res=[];sets=[]
for dfid,df in [('all',a),('ledger_strict',a[a.strict_proto_ok==1])]:
 for k in ['flip_PW','flip_PU','shared_PW_PU_flip']:
  for gap in ['g_P','paper_g']:
   temp=[]
   for t,b in df.groupby('task'):
    n=b[k].sum()
    order=b.assign(g=b[gap].abs()).nsmallest(n,'g')
    pos=b[b[k]==1]
    temp.append([len(pos),pos.both_runs.sum(),order.both_runs.sum(),pos.material_both.sum(),order.material_both.sum()])
   res.append([dfid,k,gap,*np.sum(temp,axis=0)])
pd.DataFrame(res,columns=['ledger','rule','naive_gap','n','events_in_rule','events_naive','material_rule','material_naive']).to_csv(out/'triage.csv',index=False)
# Random halves of test items with batches held apart. Fixed cutoffs on first half only.
for idx,t in enumerate(alltask[:-1]):
 x,y,y4=get(t); E,_,M,N=y.shape
 i,j=np.triu_indices(M,1)
 f=(y4[:,1].astype('i1')-y4[:,0].astype('i1')).mean(0)*100
 h=(y[:,1].astype('i1')-y[:,0].astype('i1')).mean(0)*100
 rng=np.random.default_rng(1921 if t.startswith('Massive') else 4021+idx)
 for batch in range(10):
  ind=np.argsort(rng.random((50,N)),axis=-1)
  split=np.zeros((50,N));np.put_along_axis(split,ind[:,:N//2],1,axis=1)
  for old,v1,v2 in [('114',f,h),('115',h,f)]:
   aa=split@v1.T/(N//2);bb=(1-split)@v2.T/(N-N//2)
   a1=aa[:,i]-aa[:,j];b1=bb[:,i]-bb[:,j]
   for threshold in [0,1,2,3]:
    sel=abs(a1)>=threshold-1e-9
    ok=.5+.5*np.sign(np.round(a1,8))*np.sign(np.round(b1,8))
    for n0,(num,hit) in enumerate(zip(sel.sum(1),(sel*ok).sum(1))):
     sets.append((t,batch*50+n0,old,threshold,num,hit))
df=pd.DataFrame(sets,columns=['task','split','starting_batch','threshold','n','hits'])
df.groupby(['task','starting_batch','threshold'])[['n','hits']].mean().to_csv(out/'disjoint_by_task.csv')
q=df.groupby(['starting_batch','threshold','split'])[['n','hits']].sum().reset_index()
q['fraction']=q.hits/q.n
print(q.groupby(['starting_batch','threshold'])[['n','fraction']].mean().round(3))
q.to_csv(out/'disjoint_test_sensitivity.csv',index=False)
print(pd.read_csv(out/'triage.csv').iloc[:4].to_string(index=False))
