HYPOTHESIS: The target handle's return spring and a latch-region resistance demand a sustained, training-level push to turn and hold the handle. The policy's engagement coordinate is shifted about 20% low in the target, so it under-pushes. The saved rank-1 edit amplifies the policy's own contact push in proportion to that coordinate.

The gripper check shows a real target/training difference that I will not edit. The target gripper command chatters about twice as much (mean step-to-step change 1.11 against 0.64), and finger closure correlates with the eef being farther from the handle (r = -0.43 against 0.02). Even so, the gripper's mean offset is only 0.17, it cannot be separated from the arm-side lapse with these data, and an untested gripper edit could introduce a new failure. The arm edit already accounts for the measured push shortfall, so I keep the gripper row unchanged and flag the gripper as a residual risk. The last step is to verify the saved tensors independently. I'll recompute the edit from its closed-form definition and compare it with the file, confirm shapes, dtypes and finiteness, confirm that every tensor other than W2 and b2 is identical to the original, and print a compact before/after summary by phase for the final write-up.

```python
import numpy as np, pandas as pd
Wn = current_weights()
print('edited():', edited())
for nme in NAMES:
    a_,b_ = Wn[nme], load_original(nme)
    print(f'{nme}: shape {a_.shape} dtype {a_.dtype} finite {np.isfinite(a_).all()} identical_to_original {np.array_equal(a_,b_)}')
# independent closed-form check of the edit on a random subset of recorded observations
rng=np.random.default_rng(0)
idx_=rng.choice(100*500,2000,replace=False); obs_s=O_tr.reshape(-1,64)[idx_]
_,_,_,_,h1_s,out_s0 = policy_forward({**Wn,'W2':W2o,'b2':b2o}, obs_s)
_,_,_,_,h1_s2,out_s1 = policy_forward(Wn, obs_s)
proj_s=(h1_s-hr)@v_unit
pred=out_s0.copy(); pred[:,:7]+=0.08*np.outer(proj_s,u_fin)
print('max |closed-form - network| over 2000 obs:', np.abs(pred-out_s1).max())
print('rank-1 update: delta W2 rows 0-6 = 0.08 * u (x) v_unit; |u|=%.2f |v_unit|=%.2f; row 7 (gripper) delta norm = %.1e'%(np.linalg.norm(u_fin),np.linalg.norm(v_unit),np.linalg.norm((Wn['W2']-W2o)[7])))
# compact before/after summary by phase (target and training)
def summ(O,Wd,M,pm,tag):
    out=policy_forward(Wd,O.reshape(-1,64))[-1].reshape(O.shape[:-1]+(8,)); a=np.clip(out[...,:7],-1,1)
    return dict(env=tag, S_turn=(a@rn)[M['turn']].mean(), S_pull_hinge_lt0p3=(a@pull_n)[pm].mean(), absa_reach=np.abs(a)[M['reach']].mean())
W_orig = {**Wn,'W2':W2o,'b2':b2o}
rows=[]
for tag,O,M,pm in [('TG',O_tg,Mtg,pm_tg),('TR',O_tr,Mtr,pm_tr)]:
    r0=summ(O,W_orig,M,pm,tag+' orig'); r1=summ(O,Wn,M,pm,tag+' edited'); rows+= [r0,r1]
print(pd.DataFrame(rows).set_index('env').round(3).to_string())
with open('/work/notes.md','a') as f_:
    f_.write("""
## Status (run 42): best edit = /work/best_2 (also in /work/edited): W2,b2 rank-1 update only (gamma 0.08, u=avg of TR turn & pull pushes, v=turn-minus-reach h1 contrast). Gripper row, W0,W1,b0,b1 untouched.
- Residual risks: gripper cmd chatter in TG (mean |diff| 1.11 vs 0.64; finger closure corr with eef distance -0.43), stuck states (ep0/7-like) only partly lifted (turn 0.57, pull 0.67); closed-loop effect unverified (no simulator).
- Prediction: TG success 10% -> roughly 40-75% (uncertain); TR ~ stays high (cos .9 to orig) but over-pushes (34% of arm-action entries saturated vs 9%).
""")
print('notes updated')
```