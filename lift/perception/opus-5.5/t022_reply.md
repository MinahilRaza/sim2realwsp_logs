HYPOTHESIS: The target's only change is a corrupted cube-position observation: a constant bias of (+0.0100, 0, 0) m plus white noise (σ ≈ 3 mm). The bias shifts grasps toward the cube's −x edge, where they fail. Fix A (exact input-level bias removal) is the cause-level repair.

On the 20 real target episodes, Fix A moves the commanded eef x-motion by −1.35 mm/step in the approach and about −3 mm/step in the grasp and lift phases. That re-centres toward the true cube, with modest arm-action changes (|Δa| 0.03–0.05). It also raises the gripper command slightly (+0.05 to +0.09), consistent with the policy now perceiving the gripper as better aligned. In the training environment the edit mirrors the shift. The predicted share of fragile |offset| > 2 cm grasps there falls from 7% to 1%, because the policy's natural grasp sits at −0.7 cm. So the training-env score should not collapse; this is a rough prediction under a linear-shift assumption.

One remaining risk is the noise, together with Fix A's higher a7, triggering premature gripper closing during the approach. Fingers already partly closed when they reach the cube could land on top of it. I'll compare the share of approach steps with a7 > 0 and the finger opening when the eef reaches grasp height in clean training, the recorded target, and Fix A on the target states. I'll also include Fix A on synthetic corrupted training states. If Fix A's early-close rate on target states is no higher than in clean training, and the recorded fingers are as open at arrival as in training, the noise is not hurting the approach and no extra noise edit is warranted.

```python
def approach_close_stats(o, a, n, bx):
    rows=[]
    for e in range(n):
        tg_g2c = o[e,:,g2c]-np.array([bx,0,0])
        arr = np.argmax(np.abs(tg_g2c[:,2])<0.01) if (np.abs(tg_g2c[:,2])<0.01).any() else 499
        rows.append((arr, o[e,arr,56], (a[e,:max(arr-10,1),7]>0).mean()))
    r=np.array(rows); return r
s_tr = approach_close_stats(tr['obs'],A_clean,100,0.0)
s_tg = approach_close_stats(o_tg,A_tg,20,0.0100)
s_tgA= approach_close_stats(o_tg,A_tgA,20,0.0100)   # open-loop: Fix A actions on recorded target states
s_synA=approach_close_stats(O_bn,A_A_bn,100,0.0098)
for nm,s in [('train clean',s_tr),('target recorded',s_tg),('FixA on target states',s_tgA),('FixA on synth corrupted train',s_synA)]:
    print(f'{nm:30s} arrival step med {np.median(s[:,0]):.0f}  finger gq at arrival med {np.median(s[:,1]):.4f} min {s[:,1].min():.4f}  frac a7>0 before arrival {s[:,2].mean():.3f}')
```