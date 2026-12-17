from pathlib import Path
import pandas as pd,numpy as np
out=Path(__file__).resolve().parent
r=pd.read_csv(out/'relative_gain_420.csv')
p=pd.read_csv(out/'pairs.csv').rename(columns={'A':'modelA','B':'modelB'})
z=r.merge(p,validate='one_to_one',on=['task','modelA','modelB'])
assert len(z)==420 and np.allclose(z.relative_gain,z.R_F*-1+z.R_T)
z['changed_gap']=z.lo_all10*z.hi_all10>0
z['lower_bound_over1']=z.changed_gap&(z[['lo_all10','hi_all10']].abs().min(axis=1)>1)
z['changed_sign']=z.R_F*z.R_T<0
z['gap_without_sign']=z.changed_gap&~z.changed_sign
z['over1_without_sign']=z.lower_bound_over1&~z.changed_sign
z['changed_sign_both1']=z.changed_sign&(z.R_F.abs()>=1)&(z.R_T.abs()>=1)
tab=[]
for margin in [0,.5,1,2]:
 g=np.where(abs(z.R_F)>=margin,np.sign(z.R_F),0)
 h=np.where(abs(z.R_T)>=margin,np.sign(z.R_T),0)
 tab.append(dict(margin=margin,change=int((g!=h).sum()),cross_only=int(((g!=h)&(g*h==0)).sum()),reverse=int((g*h<0).sum()),gap_interval_excludes_0=int(((g!=h)&z.changed_gap).sum())))
pd.DataFrame(tab).to_csv(out/'margin_sensitivity.csv',index=False)
z.to_csv(out/'complete_420.csv',index=False)
sc=z.groupby('task')[['changed_gap','lower_bound_over1','changed_sign','gap_without_sign','over1_without_sign','changed_sign_both1']].sum()
sc.to_csv(out/'counts.csv')
print(sc.sum().to_string())
print(tab)
print('without sign min 1', ((z.gap_without_sign)&(z.R_F.abs()>=1)&(z.R_T.abs()>=1)).sum())

