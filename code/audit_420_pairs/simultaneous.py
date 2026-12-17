"""Post-hoc family checks. No parameter fitting. Each task has two separate 24-event batches except CLINC150. Uses stored correctness indicators.""" 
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
dd=json.loads((v/'00_lock/design.json').read_text(encoding='utf-8-sig'))
rows=[];vis=[]
for k,t in enumerate(alltask):
 x,y,y4=get(t)
 names0=names if t!='CIFAR100coarse' else dd['vision_models_order']
 E,_,M,N=y.shape; i,j=np.triu_indices(M,1)
 # All relative tuning benefits. Each bootstrap draw recomputes the entire
 # panel. Range over M model errors equals max abs error over all pairs.
 q=(y[:,1].astype('i1')-y[:,0].astype('i1'))
 theta=q.mean((0,2))*100; diff=theta[i]-theta[j]
 if y4 is not None:
  mu=(y4[:,1].astype('i1')-y4[:,0].astype('i1')).mean((0,2))*100
  old=mu[i]-mu[j]
 else:old=np.full(len(i),np.nan)
 rng=np.random.default_rng(17350+k)
 batch=50
 vals=[]
 mat=q.reshape(E*M,N).T.astype(np.float32,order='C')
 for _ in range(10000//batch):
  w=rng.multinomial(E,np.ones(E)/E,size=batch)
  if t=='CLINC150':
   ix=np.argsort(cl['labels']).reshape(150,30)
   ind=ix[np.arange(150)[None,:,None],rng.integers(30,size=(batch,150,30))].reshape(batch,N)
  else:ind=rng.integers(N,size=(batch,N))
  count=np.bincount((ind+np.arange(batch)[:,None]*N).ravel(),minlength=batch*N).reshape(batch,N).astype('f')
  bs=(count@mat).reshape(batch,E,M)
  vals.append(np.einsum('be,bem->bm',w,bs)*100/(E*N))
 draws=np.concatenate(vals)
 rad,rad10=np.quantile(np.ptp(draws-theta,axis=1),[.95,.995])
 for l,(a,b) in enumerate(zip(i,j)):
  rows.append(dict(task=t,modelA=names0[a],modelB=names0[b],relative_gain=diff[l],lo_allpairs=diff[l]-rad,hi_allpairs=diff[l]+rad,lo_all10=diff[l]-rad10,hi_all10=diff[l]+rad10,older=old[l],same_direction=np.sign(old[l])==np.sign(diff[l]) if y4 is not None else None))
 print(t,round(rad10,3),sum(abs(diff)>rad10),sum(abs(diff)>rad),flush=True)
pd.DataFrame(rows).to_csv(out/'relative_gain_420.csv',index=False)

