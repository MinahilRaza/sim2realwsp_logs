HYPOTHESIS: The policy's "engagement" coordinate (layer-1 projection on the turn-minus-reach contrast) reaches only about 11 of the training turn value of 14.2 in the stalled target episodes, while the three episodes that open the door sit at 13.5-14.3. The policy's push strength is steeply tied to this coordinate, so the target handle's spring-back wins in the stalled episodes.

The projection onto this contrast direction separates the episodes cleanly. It is 14.2 in training turn steps and 10.0-11.4 in the 15 stalled target episodes. In the successes (1, 19) and near-misses (0, 7) it is 13.5-14.3, and the correlation with push strength across the 20 episodes is 0.97. This is a distributed internal-state shift of about 3 units (about 20%), amplified into a 3.5x weaker push. The target handle needs a push of about S 0.35 or more to hold, and S about 0.5 or more to turn at 0.008-0.012 rad/step. I'll now test an output-side edit that amplifies the policy's own push along its own contact-push direction, in proportion to its own engagement coordinate. The edit is a rank-1 update: W2[:7] += γ·u·vᵀ, with the bias compensated so the reach-phase mean is unchanged. Here u is the training turn push (a 7-vector), v the contrast direction, and ΔS equals γ times the projection. I'll evaluate γ = 0.03, 0.055 and 0.08 (fixed in advance from the required lift of about 0.6 at projection 11) on target stall/turn/pull steps and on training steps by phase, before saving anything.

```python
import numpy as np, pandas as pd
u = ref_turn.copy()                       # training mean turn push (7-vector); u.rn = 1
def make_edit(gamma):
    W2n = W2o.copy(); b2n = b2o.copy()
    W2n[:7,:] += gamma*np.outer(u, v_unit)
    b2n[:7]   -= gamma*u*(v_unit@hr)
    return W2n, b2n
def out_of(W2n,b2n,Obs):
    Wt=dict(W); Wt['W2']=W2n; Wt['b2']=b2n
    return policy_forward(Wt,Obs.reshape(-1,64))[-1].reshape(Obs.shape[:-1]+(8,))
pull_ref = np.clip(A_tr[Mtr['pull']][:,:7],-1,1).mean(0)
def cosv(a,b): return (a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-9)
d_tr=np.linalg.norm(O_tr[...,10:13],axis=-1); d_tg=np.linalg.norm(O_tg[...,10:13],axis=-1)
rows=[]
for gamma in [0.0,0.03,0.055,0.08]:
    W2n,b2n = make_edit(gamma) if gamma>0 else (W2o,b2o)
    o_tg=out_of(W2n,b2n,O_tg); o_tr=out_of(W2n,b2n,O_tr)
    a_tg=np.clip(o_tg[...,:7],-1,1); a_tr=np.clip(o_tr[...,:7],-1,1)
    base_tg=np.clip(out_of(W2o,b2o,O_tg)[...,:7],-1,1); base_tr=np.clip(out_of(W2o,b2o,O_tr)[...,:7],-1,1)
    St=(o_tg[...,:7]@rn); 
    stall=np.zeros(20,bool); stall[[i for i in range(20) if i not in (0,1,7,19)]]=True
    ms=Mtg['turn']&stall[:,None]
    row=dict(gamma=gamma,
      TG_stall_Spre=St[ms].mean(), TG_stall_Sclip=(a_tg@rn)[ms].mean(), TG_stall_frac_S_gt_0p5=(St[ms]>0.5).mean(), TG_stall_frac_S_gt_0p35=(St[ms]>0.35).mean(),
      TG_turn_Sclip_all=(a_tg@rn)[Mtg['turn']].mean(),
      TG_pull_cos=cosv(a_tg[Mtg['pull']],pull_ref).mean(), TG_pull_a_dot=(a_tg[Mtg['pull']]@pull_ref/np.dot(pull_ref,pull_ref)).mean(),
      TG_reach_dA=np.abs(a_tg-base_tg)[Mtg['reach']].mean(), TR_reach_dA=np.abs(a_tr-base_tr)[Mtr['reach']].mean(),
      TR_turn_cos=cosv(a_tr[Mtr['turn']],base_tr[Mtr['turn']]).mean(), TR_pull_cos=cosv(a_tr[Mtr['pull']],base_tr[Mtr['pull']]).mean(),
      TR_turn_dA=np.abs(a_tr-base_tr)[Mtr['turn']].mean(), TR_pull_dA=np.abs(a_tr-base_tr)[Mtr['pull']].mean())
    # approach distance bins: mean |dA| for steps with q<0.05
    for lo,hi in [(0.06,0.12),(0.12,0.25),(0.25,1)]:
        k_tr=(np.abs(O_tr[...,13])<0.05)&(d_tr>=lo)&(d_tr<hi); k_tg=(np.abs(O_tg[...,13])<0.05)&(d_tg>=lo)&(d_tg<hi)
        row[f'TR_dA_d{lo}-{hi}']=np.abs(a_tr-base_tr)[k_tr].mean(); row[f'TG_dA_d{lo}-{hi}']=np.abs(a_tg-base_tg)[k_tg].mean()
    rows.append(row)
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
print(pd.DataFrame(rows).set_index('gamma').round(3).T.to_string())
```