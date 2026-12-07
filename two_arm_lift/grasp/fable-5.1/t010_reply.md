HYPOTHESIS: The policy's lift onset is only weakly dependent on robot0's actual finger position (opening the fingers in a counterfactual reduces the lift command by ~25%), so with a slower robot0 gripper the lift starts before robot0's fingers reach the handle; the repair must make the lift depend more strongly on robot0's finger closure (or trigger robot0's close earlier).

The counterfactual shows a partial, not gating, dependence on g0q at lift onset (robot0-arm lift projection −0.53±0.48 out of 2.24 when g0q is set open; g1q has even less effect). Before designing the edit I need to know which inputs actually trigger the lift: at each training lift onset I will replace one observation field at a time with its value from 8 steps earlier (pre-lift) and measure the drop in the lift projection for both arms. Fields whose replacement cancels the lift are the triggers. If the trigger is mostly arm proprioception (joint positions/eef height) rather than finger state, that confirms the "timed, not gated" mechanism and tells me which pathway to strengthen (the gripper-qpos pathway) or shift.

```python
def lift_proj(a): return np.array([a[...,:7]@lift_dir[:7], a[...,8:15]@lift_dir[8:15]]).T
rows={}
for f in F:
    diffs=[]
    for e in range(100):
        l=int(T_tr.lift[e])
        if l<=8: continue
        o=tr['obs'][e][l].copy(); base=lift_proj(act(o[None]))[0]
        o2=o.copy(); o2[F[f]]=tr['obs'][e][l-8][F[f]]
        diffs.append(lift_proj(act(o2[None]))[0]-base)
    rows[f]=np.mean(diffs,0)
S=pd.DataFrame(rows, index=['r0_lift_change','r1_lift_change']).T
print(S.round(3).sort_values('r0_lift_change').to_string())
# also baseline: lift proj at l-8 and l
bp=np.array([lift_proj(act(tr['obs'][e][[int(T_tr.lift[e])-8,int(T_tr.lift[e])]]))  for e in range(100) if T_tr.lift[e]>8])
print('mean lift proj at l-8:', bp[:,0].mean(0).round(2), ' at l:', bp[:,1].mean(0).round(2))
```