HYPOTHESIS: A second weak point sits behind the turn stall. In the stuck states of episodes 0 and 7 (handle at about 1.15, hinge at 0.16-0.18) the engagement coordinate drops to 6-9 and the policy's action is nearly zero. So the edit needs to lift the pull as well as the turn push, which suggests amplifying along a direction that blends the policy's turn and pull pushes.

The pull-phase table shows that in the target, in the hinge 0.02-0.3 window, the policy's pull strength averages 0.35 versus 1.11 in training, and 57% of steps fall below 0.4. In training no step does. The successful episodes (1, 19) hold engagement coordinates of 10-15 and pull strength of 0.7-1.3. The stuck episodes sit at 6-9, with pull strength about 0 and actions of only 0.06-0.2. Turn and pull directions differ by cos 0.687. An amplification along the turn direction only gives 58% as much pull gain as turn gain, whereas one along the average of the two directions gives about 0.9 and 0.8. So I'll compare, with identical metrics, the turn-direction edit and an averaged-direction edit (u = mean of turn and pull reference pushes) at γ=0.055 and 0.08. I'll look at stall turn strength, target pull-phase strength with the fraction below 0.4, the stuck states of episodes 0 and 7, and the training side effects. The principle for choosing γ is to bring the stalled episodes' clipped turn strength to about the training value of 1.0.

```python
import numpy as np, pandas as pd
u_turn = ref_turn.copy(); u_avg = 0.5*(ref_turn + pull_ref)
def make_edit_u(gamma,u):
    W2n=W2o.copy(); b2n=b2o.copy()
    W2n[:7,:]+=gamma*np.outer(u,v_unit); b2n[:7]-=gamma*u*(v_unit@hr)
    return W2n,b2n
# unit-normalise so that gamma is "S gain per unit projection" for the turn reading in both cases
def norm_u(u): return u/(u@rn)
stall=np.ones(20,bool); stall[[0,1,7,19]]=False
msS=Mtg['turn']&stall[:,None]
pm_tg=Mtg['pull']&(O_tg[...,6]<0.3); pm_tr=Mtr['pull']&(O_tr[...,6]<0.3)
stuck=np.zeros((20,500),bool); stuck[0,193:]=True; stuck[7,192:330]=True
rows=[]
for tag,u in [('turn_dir',norm_u(u_turn)),('avg_dir',norm_u(u_avg))]:
    for gamma in (0.055,0.08):
        W2n,b2n=make_edit_u(gamma,u); o1=out_of(W2n,b2n,O_tg); o2=out_of(W2n,b2n,O_tr)
        a1=np.clip(o1[...,:7],-1,1); a2=np.clip(o2[...,:7],-1,1); b_tr=np.clip(out_of(W2o,b2o,O_tr)[...,:7],-1,1); b_tg=np.clip(out_of(W2o,b2o,O_tg)[...,:7],-1,1)
        rows.append(dict(edit=f'{tag}_g{gamma}', stall_Sturn_clip=(a1@rn)[msS].mean(), stall_frac_Spre_gt0p5=(o1[...,:7]@rn)[msS].mean(),
            TGpull_Spull=(a1@pull_n)[pm_tg].mean(), TGpull_frac_lt0p4=((a1@pull_n)[pm_tg]<0.4).mean(),
            stuck_Sturn=(a1@rn)[stuck].mean(), stuck_Spull=(a1@pull_n)[stuck].mean(), stuck_absa=np.abs(a1)[stuck].mean(),
            TR_reach_dA=np.abs(a2-b_tr)[Mtr['reach']].mean(), TG_reach_dA=np.abs(a1-b_tg)[Mtg['reach']].mean(),
            TR_turn_cos=cosv(a2[Mtr['turn']],b_tr[Mtr['turn']]).mean(), TR_pull_cos=cosv(a2[Mtr['pull']],b_tr[Mtr['pull']]).mean(),
            TR_pull_Spull=(a2@pull_n)[pm_tr].mean()))
rows.insert(0,dict(edit='orig', stall_Sturn_clip=(np.clip(o_tg_orig[...,:7],-1,1)@rn)[msS].mean(), stall_frac_Spre_gt0p5=(o_tg_orig[...,:7]@rn)[msS].mean(),
   TGpull_Spull=(np.clip(o_tg_orig[...,:7],-1,1)@pull_n)[pm_tg].mean(), TGpull_frac_lt0p4=((np.clip(o_tg_orig[...,:7],-1,1)@pull_n)[pm_tg]<0.4).mean(),
   stuck_Sturn=(np.clip(o_tg_orig[...,:7],-1,1)@rn)[stuck].mean(), stuck_Spull=(np.clip(o_tg_orig[...,:7],-1,1)@pull_n)[stuck].mean(), stuck_absa=np.abs(np.clip(o_tg_orig[...,:7],-1,1))[stuck].mean(),
   TR_reach_dA=0, TG_reach_dA=0, TR_turn_cos=1, TR_pull_cos=1, TR_pull_Spull=(np.clip(out_of(W2o,b2o,O_tr)[...,:7],-1,1)@pull_n)[pm_tr].mean()))
pd.set_option('display.width',250); pd.set_option('display.max_columns',20)
print(pd.DataFrame(rows).set_index('edit').round(3).to_string())
print('u_turn (normalised)',norm_u(u_turn).round(2)); print('u_avg  (normalised)',norm_u(u_avg).round(2))
```