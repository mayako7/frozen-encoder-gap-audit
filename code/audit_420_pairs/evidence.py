"""Final exploratory audit. Read-only access to cached V10.5-V11.6 results, no fitting.
Run with Python 3, pandas, NumPy. Output next to this script. Do not combine
model pairs as independent observations. All post hoc, including CLINC150."""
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

import hashlib
from itertools import combinations
out=Path(__file__).resolve().parent
raw=root.parent/'data/raw'
read=lambda f:json.loads(f.read_text(encoding='utf-8-sig'))
cfg=read(v/'00_lock/design.json')
assert cfg['text_models_order']==names and cfg['dev_C']==[.1,1,10]
def sg(a):return np.sign(np.round(a,8))
def cc(a,b):
 a=a-a.mean(-1,keepdims=True);b=b-b.mean(-1,keepdims=True)
 return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
def save(f,a):pd.DataFrame(a).to_csv(out/(f+'.csv'),index=False,float_format='%.8f')
def boot(contrast,gains,t,seed,reps=2000):
 # Whole episode resampling, shared test columns, all pairs share draws.
 # gains = 24 x models x items, accuracy delta, as signed values.
 E,M,N=gains.shape; gen=np.random.default_rng(seed); vals=[]
 mat=gains.reshape(E*M,N).T.astype(float)
 for _ in range(reps//40):
  ep=gen.multinomial(E,[1/E]*E,size=40)
  if t=='CLINC150':
   ix=np.argsort(cl['labels']).reshape(150,30)
   ind=ix[np.arange(150)[None,:,None],gen.integers(30,size=(40,150,30))].reshape(40,N)
  else:ind=gen.integers(N,size=(40,N))
  wt=np.bincount((ind+np.arange(40)[:,None]*N).ravel(),minlength=40*N).reshape(40,N)
  g=(wt@mat).reshape(40,E,M)
  ii,jj=np.triu_indices(M,1);d=np.sign(g[:,:,ii]-g[:,:,jj])
  vals.append(np.einsum('be,bep->b',ep,(contrast[None,:,:]*d+1)/2)/(E*len(ii)))
 return np.percentile(np.concatenate(vals),[2.5,97.5])
def dnorm(t,names):
 if t=='CLINC150':
  tr=pd.read_parquet(raw/'v11_6/clinc150/train_clean.parquet').label.to_numpy()
  ids=[]
  for e in range(24):
   fix=np.random.default_rng([1160317,0]); rng=np.random.default_rng([1160317,1,e]);D=[]
   for k in range(150):
    ix=fix.permutation(np.flatnonzero(tr==k)); n=len(ix)//2
    D.extend(rng.permutation(ix[:n])[:16]);rng.permutation(ix[n:])
   ids.append(D)
 else:
  ids=[]
  for e in range(24):
   d=np.load(v/f'B_dev/checkpoints/{t}_ep{e:02d}.npz')
   ids.append(d['D_raw_ids']); assert not np.intersect1d(ids[-1],np.r_[d['deploy_tr_raw'],d['deploy_va_raw']]).size
 norms=[]
 for m in names:
  folders=[raw/a/'mteb_embs'/(t+'Classification') for a in ['v10_4','v10_3']]
  if t=='Banking77':folders.append(raw/'v10_2/mteb_banking77_embs')
  if t=='CLINC150':folders=[raw/'v11_6/clinc150/embs_train']
  if t=='CIFAR100coarse':folders=[raw/'v11_1/cifar100_fresh6_embs']
  f=next(folder/(m+'_train.npy') for folder in folders if (folder/(m+'_train.npy')).exists())
  z0=np.load(f,mmap_mode='r')
  a=[]
  for sub in ids:
   r=z0[sub].astype(float)
   if t=='CIFAR100coarse':r/=np.linalg.norm(r,axis=1,keepdims=True)
   a.append([np.sqrt((r*r).sum(1).mean()),np.sqrt(r.var(0).sum())])
  norms.append(a)
 return np.array(norms).transpose(2,1,0)
rows=[]; details=[]; modelrows=[];codes=[];flags=[]; tables=[]; pools=[]
for k,t in enumerate(alltask):
 x,y,y4=get(t)
 M=x.shape[-1]; nm=names if M==10 else cfg['vision_models_order']
 assert np.isin(y,[0,1]).all()
 i,j=np.triu_indices(M,1)
 def gap(a):return a[...,i]-a[...,j]
 def score(a,b):return .5+.5*sg(gap(a))*sg(gap(b))
 def acc(a,b):return score(a,b).mean()
 u=y.mean(-1)*100;F,T=u.mean(0);g=u[:,1]-u[:,0]
 L,Q,H=x.mean(1).transpose(1,0,2); delta=H-Q
 d=x[:,:,2]-x[:,:,1]
 norm,cent=dnorm(t,nm)
 A=score(delta,g);agree=score(d[:,:6].mean(1),d[:,6:].mean(1))
 pred=sg(gap(delta)); lo,hi=boot(pred,y[:,1].astype('i1')-y[:,0].astype('i1'),t,119130+k)
 base=gap(Q);db=gap(delta);target=gap(g)
 drop=np.array([A[:,(i!=id)&(j!=id)].mean() for id in range(M)])
 cvals=np.stack([np.load((root/f'v11_6/C_external/checkpoints_deploy/ep{e:02d}.npz') if t=='CLINC150' else v/f'C_deploy/checkpoints/{t}_ep{e:02d}.npz')['chosen_C'] for e in range(24)])
 if t=='CLINC150':cvals=cvals[:,[list(cl['names']).index(n) for n in nm]]
 row=dict(task=t,encoders=M,mean_dev_shift=delta.mean(),mean_R_gain=g.mean(),dev_repeatability=agree.mean(),response=A.mean(),lo=lo,hi=hi,first_split=acc(d[:,0],g),first6=acc(d[:,:6].mean(1),g),second6=acc(d[:,6:].mean(1),g),smaller_step_C01=acc(L-Q,g),best3=acc(x.mean(1).max(1)-Q,g),lower_score=acc(-Q,g),higher_score=acc(Q,g),smaller_norm=acc(-norm,g),smaller_centered_norm=acc(-cent,g),fraction_R_Cgt1=(cvals>1).mean(),R_Ceq10=(cvals==10).mean(),LOMO_min=drop.min(),LOMO_max=drop.max(),response_corr=cc(delta,g),baseline_pair_order_agreement=acc(Q,u[:,0]),full_winner_fixed=nm[F.argmax()],full_winner_tune=nm[T.argmax()],user_argmax_C1=nm[Q.mean(0).argmax()],user_argmax_C10=nm[H.mean(0).argmax()],gain_spread=np.ptp(T-F),meanrank_flips=(sg(gap(F))*sg(gap(T))<0).sum(),fixed_loss_if_tuned_Ftop=F.max()-F[T.argmax()],tuned_loss_if_fixed_Ftop=T.max()-T[F.argmax()],full_P_H_switch=(1-(wins(Q)*wins(H)).sum(1)).mean(),tie_fraction=(sg(db)*sg(target)==0).mean())
 if y4 is not None:
  ag=y4.mean(-1)*100;old=ag[:,1]-ag[:,0]
  row.update(V114_R_averaged=acc(delta.mean(0),old.mean(0)),V115_R_averaged=acc(delta.mean(0),g.mean(0)),R_both_dir_flips=((sg(gap(F))*sg(gap(T))<0)&(sg(gap(F))==sg(gap(ag[:,0].mean(0))))&(sg(gap(T))==sg(gap(ag[:,1].mean(0))))).sum())
 rows.append(row)
 for l,m in enumerate(nm):
  modelrows.append(dict(task=t,model=m,D_C1=Q[:,l].mean(),D_C10=H[:,l].mean(),D_shift=delta[:,l].mean(),R_fixed=F[l],R_tuned=T[l],R_gain=T[l]-F[l],R_Cgt1=(cvals[:,l]>1).mean(),mean_RMS=norm[:,l].mean()))
 for r,(a,b) in enumerate(zip(i,j)):
  details.append(dict(task=t,A=nm[a],B=nm[b],dev_repeatability=agree[:,r].mean(),response=A[:,r].mean(),D_relative_shift=db[:,r].mean(),R_relative_gain=target[:,r].mean(),R_F=F[a]-F[b],R_T=T[a]-T[b]))
 for l in range(24):
  codes.append(dict(task=t,ep=l,dev_agree=agree[l].mean(),dev_delta=delta[l].mean(),gain=g[l].mean(),hit=A[l].mean(),norm_hit=score(-norm,g)[l].mean()))
 for c0 in [0,1,2,3]:
  take=abs(db)>=c0
  if take.sum():flags.append(dict(task=t,min_dev_response=c0,n=take.sum(),coverage=take.mean(),agreement=A[take].mean()))
 for n in range(2,M+1):
  sets=np.array(list(combinations(range(M),n)))
  f=F[sets];tt=T[sets]
  pools.append(dict(task=t,size=n,n=len(sets),change=(f.argmax(1)!=tt.argmax(1)).mean(),F_loss=(f.max(1)-(wins(tt)*f).sum(1)).mean(),T_loss=(tt.max(1)-(wins(f)*tt).sum(1)).mean()))
save('tasks',rows);save('encoders',modelrows);save('pairs',details);save('episodes',codes);save('thresholds',flags);save('subsets',pools)

# Cross-version ledger and feature controls
reg=pd.read_csv(root/'v11_4/00_lock/task_registry.csv').set_index('task')
stats=[];v4v5=[];vision=[];alls=[]
for t in alltask:
 x,y,y4=get(t);M=x.shape[-1]; nm=names if M==10 else cfg['vision_models_order']
 if t!='CLINC150':assert reg.loc[t,'models'].split(';')==nm
 i,j=np.triu_indices(M,1)
 norm,cent=dnorm(t,nm)
 Q=x.mean(1)[:,1];d=x.mean(1)[:,2]-Q
 g=(y[:,1].mean(-1)-y[:,0].mean(-1))*100
 m=(abs(norm-1)<1e-4).all(0)
 assert m.sum()==(5 if M==10 else 6)
 stats.append(dict(task=t,classes=150 if t=='CLINC150' else reg.loc[t,'n_classes'],unit_models=int(m.sum()),**{tag:np.mean(score(r,g)[:,m[i]&m[j]]) for r,tag in [(d,'response_unit'),(-cent,'centered_unit'),(-Q,'lower_unit')]},D_signal_vs_all_R=acc(d.mean(0),g.mean(0)),response_diff_vs_01_gain=acc(x.mean(1)[:,1]-x.mean(1)[:,0],g)))
 for ix0 in range(M):
  alls.append(dict(task=t,encoder=nm[ix0],centered_D=cent[:,ix0].mean(),rms_D=norm[:,ix0].mean(),R_gain=g[:,ix0].mean(),D_shift=d[:,ix0].mean(),unit=bool(m[ix0])))
 if y4 is None:continue
 for a0,b0 in zip(i,j):
  q0=dict(task=t,mA=nm[a0],mB=nm[b0])
  for version,arr in [('114',y4),('115',y)]:
   dif=(arr[:,:,a0].astype('i1')-arr[:,:,b0].astype('i1')).mean(-1)*100
   q0['F'+version],q0['T'+version]=dif.mean(0)
   q0['flipN'+version]=int((dif.prod(1)<0).sum())
  v4v5.append(q0)
 if t!='CIFAR100coarse':continue
 # Paired simultaneous intervals for 15 x 3 contrasts per run in vision.
 for version,arr in [('114',y4),('115',y)]:
  E,K,M,N=arr.shape
  def contrasts(mu):
   gaps=mu[...,i]-mu[...,j]
   return np.concatenate([gaps,gaps[...,1:2,:]-gaps[...,0:1,:]],-2)
  point=contrasts(arr.mean((0,3))*100)
  mat=arr.reshape(-1,N).T.astype(float)
  rnd=np.random.default_rng(11791);res=[]
  for r in range(100):
   w=rnd.multinomial(E,np.ones(E)/E,size=50)
   iv=rnd.integers(N,size=(50,N))+N*np.arange(50)[:,None]
   count=np.bincount(iv.ravel(),minlength=50*N).reshape(50,N)
   u=np.einsum('be,beum->bum',w,(count@mat).reshape(50,E,K,M))*100/(E*N)
   res.append(contrasts(u))
  sim=np.concatenate(res)
  # shared CIFAR items and training repeats across all six encoders
  rad=np.quantile(abs(sim-point).max((1,2)),.95)
  ll,hh=np.percentile(sim,[2.5,97.5],axis=0)
  for j0,(a0,b0) in enumerate(zip(i,j)):
   for k0,label in enumerate(['F','T','T_minus_F']):
    pt=point[k0,j0]
    vision.append(dict(version=version,A=nm[a0],B=nm[b0],contrast=label,pp=pt,lo95=ll[k0,j0],hi95=hh[k0,j0],sim45lo=pt-rad,sim45hi=pt+rad))
save('norm_control',stats);save('centered',alls);save('vision_all',vision);save('repeat_batches',v4v5)
g=pd.read_csv(root/'v10_5/sec1_mteb/sec1_mteb_360pairs_master.csv')
g['task']=g.task.str.replace('Classification','')
g=g.merge(pd.DataFrame(v4v5),on=['task','mA','mB'],validate='1:1')
assert len(g)==360
g['both_runs']=(sg(g.F114)*sg(g.T114)<0)&(sg(g.F115)*sg(g.T115)<0)&(sg(g.F114)==sg(g.F115))
g['min_gap']=abs(g[['F114','F115','T114','T115']]).min(axis=1)
g['aligned']=g.both_runs & (sg(g.F114)==sg(g.g_P))
g['material_both']=g.both_runs & (g.min_gap>=1.)
g.to_csv(out/'timeline.csv',index=False)
counts=[]
for pool,df in [('all',g),('ledger_strict',g[g.strict_proto_ok==1])]:
 for col in ['flip_PW','flip_PU','both1_PW','both1_PU','shared_PW_PU_flip','shared_PW_PU_both1']:
  for flag in [1,0]:
   u=df[df[col]==flag]
   counts.append(dict(pool=pool,flag=col,value=flag,n=len(u),n_tasks=u.task.nunique(),opposite_both_runs=u.both_runs.sum(),F_aligns_P_and_opposite_in_both=u.aligned.sum(),min1_four_gaps=u.material_both.sum(),min05_four_gaps=((u.min_gap>=.5)&u.both_runs).sum()))
save('timeline_counts',counts)
frame=pd.read_csv(out/'tasks.csv').merge(pd.DataFrame(stats),on='task')
rels=[]
for group,table in [('all',frame),('MTEB8',frame.iloc[:8]),('omit_both_MASSIVE',frame[~frame.task.str.startswith('Massive')]),('omit_CLINC150',frame.iloc[:-1])]:
 for signal in ['dev_repeatability','classes','mean_dev_shift','baseline_pair_order_agreement','fraction_R_Cgt1']:
  fn=lambda a:a[signal].corr(a.response,method='spearman')
  vals=[fn(table.drop(index=z))for z in table.index]
  rels.append(dict(panel=group,indicator=signal,rho=fn(table),drop_one_min=min(vals),drop_one_max=max(vals)))
save('associations',rels)

