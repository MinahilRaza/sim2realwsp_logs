HYPOTHESIS: The target handle has a strong return spring: under weak push (S<0.35) it springs back at -0.005 to -0.008 rad/step, whereas in training it stays put, while under strong push it turns at about 0.008-0.012 rad/step, nearly the training rate. The policy fails because in the target's contact geometry it pushes at only 20% of its usual strength (S about 0.2 vs 0.7), which is not enough to turn the handle or to hold it down.

The new rate table explains the stall. In the target, weak pushes make the handle retract, and the near-miss episodes show it. In ep 7 the handle turned to 1.44, then fell back to 0.1 while the hinge was only 0.18-0.28. In ep 0 the handle turned to 1.42, then slid back to 1.15 and the door stayed at 0.16. Strong pushes (S>0.5) turn the handle at 0.0079-0.0124 rad/step across 0.1-0.9 rad, close to the training rates of 0.0101-0.0159. So the missing ingredient is a sustained, train-strength push, in the turn phase and again while pulling (target pull strength is about 0.7 of training). Now I'll find which hidden units carry the lost push. For each layer-1 unit I'll compute its contribution along the training contact-push direction in training turn steps and in target turn steps, and its contribution during reach, where behaviour is already correct and must not change. Units that lose a lot of push in the target and are silent in reach are the ones whose output columns can be scaled with a physical rationale ("the handle now needs a firmer, longer push").

```python
import numpy as np, pandas as pd
W = current_weights()
def fwd(Obs):
    o = Obs.reshape(-1,64); r = policy_forward(W, o); return r
_,_,h0_tr_,_,H1_tr,_ = fwd(O_tr); _,_,h0_tg_,_,H1_tg,_ = fwd(O_tg)
H1_tr = H1_tr.reshape(O_tr.shape[0],500,-1); H1_tg = H1_tg.reshape(O_tg.shape[0],500,-1)
W2o = load_original('W2'); b2o = load_original('b2')
def masks(O):
    q=np.abs(O[...,13]); d=np.linalg.norm(O[...,10:13],axis=-1); hg=O[...,6]
    reach=(q<0.05)&(d>0.06)&(hg<0.02)
    turn=(q>=0.05)&(d<0.08)&(hg<0.02)
    pull=(hg>=0.02)
    return dict(reach=reach,turn=turn,pull=pull)
Mtr=masks(O_tr); Mtg=masks(O_tg)
print({k:(int(Mtr[k].sum()),int(Mtg[k].sum())) for k in Mtr})
ref_turn = np.clip(policy_forward(W,O_tr[Mtr['turn']])[-1][:,:7],-1,1).mean(0); rn = ref_turn/np.dot(ref_turn,ref_turn)
print('ref turn dir', ref_turn.round(2))
# per-unit contribution along rn: c_j = (W2[:7,j]·rn) * h1_j
w_proj = W2o[:7,:].T @ rn      # (256,)
def unit_mean(H,M): return {k: (H[M[k]]*w_proj).mean(0) for k in M}
Ctr = unit_mean(H1_tr,Mtr); Ctg = unit_mean(H1_tg,Mtg)
bproj = b2o[:7]@rn
print('S contributions: bias',bproj.round(3),' sum units TR turn',Ctr['turn'].sum().round(3),' TG turn',Ctg['turn'].sum().round(3))
deficit = Ctr['turn']-Ctg['turn']
order = np.argsort(-np.abs(deficit))
rows=[]
for j in order[:25]:
    rows.append(dict(unit=j, deficit=deficit[j], TR_turn=Ctr['turn'][j], TG_turn=Ctg['turn'][j], TR_reach=Ctr['reach'][j], TG_reach=Ctg['reach'][j],
                     TR_pull=Ctr['pull'][j], TG_pull=Ctg['pull'][j], absW=np.abs(W2o[:7,j]).sum()))
dfu=pd.DataFrame(rows).round(3); pd.set_option('display.width',200); print(dfu.to_string())
print('cum share of deficit top 10/25/50/100:', [ (np.sort(np.abs(deficit))[::-1][:n].sum()/np.abs(deficit).sum()).round(2) for n in (10,25,50,100)])
print('net deficit (signed sum)', deficit.sum().round(3), ' pos part', deficit[deficit>0].sum().round(3), ' neg part', deficit[deficit<0].sum().round(3))
```