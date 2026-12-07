HYPOTHESIS: The target delays each action by 2 control steps (with about 0.7× joint response), so the policy keeps correcting errors its two pending actions are already fixing. It overshoots and rings at 1.5–2.5 Hz in its high-gain directions, which misplaces the fingers and leaks into the gripper decision, giving early, high or off-centre grasps.

Run 64 shows V2's off-diagonal terms come from the policy's strongly coupled velocity feedback K_v; for example, joint 4's output responds +5.9 to joint 0's velocity. Its mixing (up to 0.26) is what bends action directions when pre-activations are saturated. The diagonal-only version keeps directions (cos 0.988–0.991) and still removes the hold-phase oscillatory mode. But it damps the approach mode less (0.922 vs 0.898) and is near-marginal for a 3-step delay (0.999). So there is a real trade-off: V1 is mild and faithful but leaves a 1.8 Hz hold mode at 0.916; V2 is most robust in the model but distorts saturated motions and depends on K_v. Its reliability hinges on whether K_v (and hence the map) is consistent across states. K_q was very consistent (sd 0.01–0.02). I now compute the V2 map per episode, in both the pre-grasp and hold phases, for training and target states. I'll also compute the gripper low-frequency fluctuation for V2-diag so the comparison is on the same metric. If V2's diagonal varies by more than about ±0.1 across states, the averaged velocity anticipation is unreliable and I'll stay with V1 or V2-diag.

```python
def v2_map_from(S, Jk):
    Kq_,Kv_,Ka_=[k[:7] for k in policy_jac(W,S,Jk)]
    X_=Kq_@np.diag(P)+Kv_@np.diag(Pv)+Ka_@np.diag(Pa)
    return np.linalg.inv(np.eye(7)-X_), X_
res={'pre_tr':[], 'hold_tr':[], 'pre_tg':[], 'hold_tg':[]}
for e in range(0,100,7):
    o=tr['obs'][e]; z=o[:,F['cube_pos']][:,2]; tl=int(np.argmax(z>0.84)) if (z>0.84).any() else 450
    res['pre_tr'].append(np.diag(v2_map_from(o[40:max(41,tl-15)],Jpre)[0]))
    res['hold_tr'].append(np.diag(v2_map_from(o[min(tl+20,480):499],Jhold)[0]))
for e in range(20):
    o=tg['obs'][e]; z=o[:,F['cube_pos']][:,2]; tl=int(np.argmax(z>0.84)) if (z>0.84).any() else 450
    res['pre_tg'].append(np.diag(v2_map_from(o[40:max(41,tl-15)],Jpre)[0]))
    res['hold_tg'].append(np.diag(v2_map_from(o[min(tl+20,480):499],Jhold)[0]))
for k,v in res.items():
    v=np.array(v); print(f"{k:8s} V2 diag mean {np.round(v.mean(0),3)} sd {np.round(v.std(0),3)}")
print("a7lf V2diag:", [a7_fluct(tuple(np.vstack([Mv_d@k[:7],k[7:]]) for k in K),mtg,1.0) for K in (Kpre,Khold)],
      " V1:", [a7_fluct(tuple(np.vstack([Msm2@k[:7],k[7:]]) for k in K),mtg,1.0) for K in (Kpre,Khold)],
      " V2:", [a7_fluct(tuple(np.vstack([Mv@k[:7],k[7:]]) for k in K),mtg,1.0) for K in (Kpre,Khold)],
      " train-orig:", [a7_fluct(K,mtr,1.0) for K in (Kpre,Khold)])
```