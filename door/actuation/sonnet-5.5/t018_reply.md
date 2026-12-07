HYPOTHESIS: the target applies commands after a 2-step delay with about half the controller stiffness (kp ≈ 25-32 against 50, scale unchanged), so the arm moves less per command, the handle sweep is slower, and the policy often ends in a stall state (joints 2 and 3 saturated at +1, handle at about 1.1 rad) that it only rarely reaches in training.

The regression gives for the target kp ≈ 26 ± 3 (joint 0) and 32 ± 2 (joint 1), and the training data returns kp ≈ 51-56 for a true 50, so the estimator is biased high by about 5-10% and the target kp is probably about 24-29, i.e. about 0.5x. Delay 2 is clearly best (0.27 mrad against 0.53 and 0.68). I'll record this in the notes, then check whether the training failures (6 of 100) are also stalls in the same kind of state as the target stalls. If so, the target is pushing the policy into a failure basin that already exists, and that tells me what to fix.

```python
notes = """# NOTES (run 17)
## Findings
- Train succ 94% (100 eps), target 55% (20 eps; matched train eps 0..19: 90%).
- Step-0 obs identical. Target arm does not move for the first 2 steps (dq=0 exactly) -> ACTION DELAY of 2 control steps (rewards[t]=f(obs[t+1]) in both envs => obs are NOT delayed).
- Exact 1-step model (critically damped, goal=q+0.05a, dt=.05): fits train with kp=50 (R2 .995-.999 j0,j1). Target: delay 2 best (rms .27 vs .53 (d1) .68 (d3) mrad j0+j1); kp ~26 (j0) 32 (j1) from A coef; estimator reads 51-56 on train(true 50) => target kp ~ 24-29 => ~0.5x; action scale ~1.
- Target failures (9/20): 7 stall w/ handle 1.03-1.16 rad, hinge ~0.04 (policy output ~constant: j2,j3 = +1 saturated, others .5), q drifted (q0 .53 vs .21 train). Ep 9 also fails in train (never reaches handle).
- Target successes finish ~260-350 vs ~170-190 in train (slower).
- Group swap at stall: output driven mostly by joint_pos/sin/cos/eef_quat/joint_vel (arm config differs from train).
## Edits so far: none
"""
open('/work/notes.md','w').write(notes)
# train failures: where do they stall?
fail_tr=[e for e in range(100) if not tr['success'][e]]
print('train fail eps', fail_tr)
Otr_all, Atr_all = tr['obs'], tr['actions']
for e in fail_tr:
    seg=Atr_all[e,400:500,:7]
    print(e,'handle',Otr_all[e,450,13].round(2),'hinge',Otr_all[e,450,6].round(3),'mean a',seg.mean(0).round(2),'q',Otr_all[e,450,14:21].round(2), 'ep return',round(float(tr['episode_return'][e])))
print('target stall mean a (ep2,4,5,11..)', np.mean([A_tg[e,350:450,:7].mean(0) for e in fail_tg if e!=9],0).round(2))
print('target stall q', np.mean([O_tg[e,400,14:21] for e in fail_tg if e!=9],0).round(2))
```