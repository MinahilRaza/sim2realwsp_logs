HYPOTHESIS: The policy's push is tied to an internal engagement coordinate that sits about 20% too low in the stalled target episodes. The target handle springs back under weak push, so amplifying the policy's own push along its own engagement direction should lift it above the hold-and-turn threshold without changing the reach phase.

The rank-1 edit behaves as designed. At γ=0.055 the stalled target episodes get push strength 0.94 pre-clip and 0.78 clipped (from 0.33 and 0.30), and 80% of their turn steps now exceed 0.5. The target pull-phase strength rises from 0.48 to 0.82 of the training pull, and reach-phase changes are small (training reach |Δa| 0.019, far-approach about 0.01). γ=0.03 is under-powered and γ=0.08 pushes beyond training strength with larger side effects, so I'll take γ=0.055 from the rule "lift the stall coordinate by about 0.6". Before choosing it, I must compare it with two fundamentally different fixes on identical metrics: (B) a global arm-output gain on W2[:7], b2[:7], and (D) scaling the output columns of turn-selective units, using a fixed selection rule with no search. I'll also check per-episode target push strength for all 20 episodes, the 100 training episodes for robustness across initial states, and then save γ=0.055 as the provisional best edit.

```python
import numpy as np, pandas as pd, shutil
def metrics(W2n,b2n,tag):
    o_tg=out_of(W2n,b2n,O_tg); o_tr=out_of(W2n,b2n,O_tr)
    a_tg=np.clip(o_tg[...,:7],-1,1); a_tr=np.clip(o_tr[...,:7],-1,1)
    base_tg=np.clip(out_of(W2o,b2o,O_tg)[...,:7],-1,1); base_tr=np.clip(out_of(W2o,b2o,O_tr)[...,:7],-1,1)
    St=(o_tg[...,:7]@rn); stall=np.ones(20,bool); stall[[0,1,7,19]]=False; ms=Mtg['turn']&stall[:,None]
    return dict(edit=tag, stall_Spre=St[ms].mean(), stall_Sclip=(a_tg@rn)[ms].mean(), stall_frac_gt0p5=(St[ms]>0.5).mean(),
        TG_pull_dot=(a_tg[Mtg['pull']]@pull_ref/np.dot(pull_ref,pull_ref)).mean(),
        TG_reach_dA=np.abs(a_tg-base_tg)[Mtg['reach']].mean(), TR_reach_dA=np.abs(a_tr-base_tr)[Mtr['reach']].mean(),
        TR_turn_cos=cosv(a_tr[Mtr['turn']],base_tr[Mtr['turn']]).mean(), TR_pull_cos=cosv(a_tr[Mtr['pull']],base_tr[Mtr['pull']]).mean(),
        TR_turn_Sclip=(a_tr@rn)[Mtr['turn']].mean()), (o_tg,o_tr)
res=[]
# C: rank-1 engagement-gated push (chosen), gamma fixed from the required lift
W2c,b2c=make_edit(0.055); r,(o_tg_c,o_tr_c)=metrics(W2c,b2c,'rank1_gamma0.055'); res.append(r)
# B: global arm-output gain (rows 0-6 of W2 and b2)
for g in (1.5,2.0,3.0):
    W2b=W2o.copy(); b2b=b2o.copy(); W2b[:7]*=g; b2b[:7]*=g
    res.append(metrics(W2b,b2b,f'global_gain_{g}')[0])
# D: scale output columns of turn-selective units (fixed rule: TG turn contribution>0.005, |reach contribution| (TR and TG) <0.01)
selD=np.where((Ctg['turn']>0.005)&(np.abs(Ctr['reach'])<0.01)&(np.abs(Ctg['reach'])<0.01))[0]
print('D selected units', len(selD))
for s_ in (3.0,5.0):
    W2d=W2o.copy(); W2d[:7,selD]*=s_
    res.append(metrics(W2d,b2o,f'unit_scale_{s_}x_{len(selD)}u')[0])
pd.set_option('display.width',250); pd.set_option('display.max_columns',20)
print(pd.DataFrame(res).set_index('edit').round(3).to_string())
# per-episode check of chosen edit in TG turn phase
St_c=(o_tg_c[...,:7]@rn); St_0=(out_of(W2o,b2o,O_tg)[...,:7]@rn)
print('TG per-episode turn-phase S_pre  orig -> edit')
print(np.array([[St_0[e][Mtg['turn'][e]].mean() if Mtg['turn'][e].any() else np.nan for e in range(20)],[St_c[e][Mtg['turn'][e]].mean() if Mtg['turn'][e].any() else np.nan for e in range(20)]]).round(2))
# TR robustness: per-episode turn S pre-clip and fraction of TR episodes whose turn-phase mean S >0.5 before/after
St_tr_c=(o_tr_c[...,:7]@rn); St_tr_0=(out_of(W2o,b2o,O_tr)[...,:7]@rn)
pe0=np.array([St_tr_0[e][Mtr['turn'][e]].mean() for e in range(100) if Mtr['turn'][e].any()]); pe1=np.array([St_tr_c[e][Mtr['turn'][e]].mean() for e in range(100) if Mtr['turn'][e].any()])
print('TR per-episode turn S: orig min/mean', pe0.min().round(2), pe0.mean().round(2), ' edit min/mean', pe1.min().round(2), pe1.mean().round(2))
save_edit('W2', W2c.astype(np.float32)); save_edit('b2', b2c.astype(np.float32))
shutil.copytree('/work/edited','/work/best_1',dirs_exist_ok=True)
print('saved', edited())
```