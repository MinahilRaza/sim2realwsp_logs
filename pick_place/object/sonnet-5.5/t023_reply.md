HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's grasp is a fixed "plunge + close" programme: the close starts at hand z ≈ 0.95, and the fingers take ~6 steps to close while the hand drops ~2.5 cm, so contact happens at ~0.925, right at the top of the shorter carton. The programme's trigger and depth hardly depend on the carton's height, so the fingers catch the tapered top. Target successes depend on a chance retry (reopen-and-redescend) when the first contact slips.

The per-step detail shows how it unfolds. In seed 0 the fingers stopped at width 0.043 on the upper part of the carton at z ≈ 0.92, the policy's gripper output dipped (driven by joint_acc +2.9 and gripper_qvel +2.0 in the substitution test), the fingers reopened while the hand kept sinking, and the re-close at z = 0.895 succeeded. In seed 1 the hand stopped on contact (|q̇| fell to 0.075), which confirmed the close, the fingers pinched the gable fin down to 0.010, and the carton was later dropped. So the success-relevant quantity is the hand height at close onset, set by when the plunge-and-close programme fires. Next I'll find what triggers that programme. At the plunge onset (first step after 30 where the intended vertical motion is below -8 mm), I'll substitute each input group with its value 1, 2 or 4 steps earlier and measure the change in intended dz and gripper pre-activation. If relative-position inputs (alignment) dominate the trigger, that is a lever for a carton-aware delay; if it is mainly joint state, the programme is driven by the arm's own progress.

```python
def plunge_onset(ob, e, start=30):
    X = ob[e]; a=np.clip(preout(X),-1,1); q=X[:,O['joint_pos']]
    dp = fk_pos(q+0.05*a[:,:7])-fk_pos(q)
    idx = np.where(dp[start:,2]<-0.008)[0]
    return start+idx[0] if len(idx) else -1, dp
po_tr = [(e,plunge_onset(otr,e)[0]) for e in range(100)]
po_tg = [(i,plunge_onset(otg,i)[0]) for i in range(20)]
print('onset vs close (train) median diff', np.median([c-p for (e,p),(e2,c) in zip(po_tr,ec_tr) if p>0 and c>0]))
print('target onset/close', [(int(seeds[i]),p,c) for (i,p),(i2,c) in zip(po_tg,ec_tg)])
def subst_dp(ob, ev, back):
    X1 = np.stack([ob[e,t] for e,t in ev if t>=back]); X0 = np.stack([ob[e,t-back] for e,t in ev if t>=back])
    def dpz(X):
        a=np.clip(preout(X),-1,1); q=X[:,O['joint_pos']]; return (fk_pos(q+0.05*a[:,:7])-fk_pos(q))[:,2]*1000, preout(X)[:,7]
    b,gb = dpz(X1)
    res={'base':(np.round(np.median(b),1), np.round(np.median(gb),2))}
    for g in groups:
        Xs=X1.copy(); Xs[:,O[g]]=X0[:,O[g]]; d,gg=dpz(Xs)
        res[g]=(np.round(np.median(d-b),1), np.round(np.median(gg-gb),2))
    Xs=X0; d,gg=dpz(Xs); res['ALL']=(np.round(np.median(d-b),1),np.round(np.median(gg-gb),2))
    return res
for back in [1,2,4]:
    print('back',back,'TRAIN', subst_dp(otr,po_tr,back))
```