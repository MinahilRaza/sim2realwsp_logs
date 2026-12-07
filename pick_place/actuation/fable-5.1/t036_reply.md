HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm (2-step dead time + half stiffness) responds with only ≈0.62× the velocity for the same commands, so the cue fires too early and the coordination breaks.

The field swap shows that at the matched height the surrogate policy was already closing (fingers at 0.030 and moving) whereas the real fingers were still fully open — so the surrogate's gripper state during the approach differs (partially-closed, oscillating fingers), and the decision-critical fields are gripper_qvel/qpos, joint_vel and joint_acc. I will compare the finger-opening statistics during the approach between the recordings and the surrogate (both environments) to see whether my finger model lets the fingers drift closed under alternating commands more than the real gripper does, which would explain the later effective close and the low grasps.

```python
def finger_stats(env, E, Ssur):
    rec=[]; surr=[]
    for e in range(E):
        o=env['obs'][e]; tc=int((dtr if env is tr else dtg).t_close[e]); tc=max(tc,25)
        rec.append([o[tc-25:tc-5,60].mean(), (o[tc-25:tc-5,60]<0.037).mean(), np.abs(np.diff(np.sign(env['actions'][e,tc-25:tc-5,7]))).mean()/2])
        r=Ssur.run(o[0], T=200); O=r['O']; A=r['ACT']; cs=close_stats(O,A); ts=max(cs[0],25) if cs[0]>0 else 150
        surr.append([O[ts-25:ts-5,60].mean(), (O[ts-25:ts-5,60]<0.037).mean(), np.abs(np.diff(np.sign(A[ts-25:ts-5,7]))).mean()/2])
    rec=np.array(rec); surr=np.array(surr)
    print('recorded: mean finger %.4f, frac<0.037 %.2f, a7 flip rate %.2f'%tuple(rec.mean(0)))
    print('surrogate: mean finger %.4f, frac<0.037 %.2f, a7 flip rate %.2f'%tuple(surr.mean(0)))
print('TRAIN approach window (25..5 steps before sustained close):'); finger_stats(tr, 20, TS_tr)
print('TARGET:'); finger_stats(tg, 20, TS_tg)
# recorded finger response to alternating commands: find segments where a7 flips every step and see finger motion
e=1; o=tr['obs'][e]; a=tr['actions'][e]
print('rec ep1 t=60..95 a7', np.round(a[60:95,7],1)); print('fingers', np.round(o[60:95,60],4))
```