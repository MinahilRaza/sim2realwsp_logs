HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities and uses velocity/acceleration feedback for the arm; the target arm (2-step dead time + half stiffness) responds with ≈0.62× velocity and ≈0.53× acceleration, so the gripper cue fires early and the arm's bang-bang stabilisation turns into slow limit cycles.

The regression on pre-grasp data is not informative for the saturated joints (joint 1's action is +1 throughout, so A and B are collinear), and the idealised ω=7.07 model already reproduces the recorded step response exactly, so the surrogate's lower close height is not a plant-gain issue. I will trace training episode 0 step by step (recorded vs surrogate: hand height, horizontal offset, gripper command, finger opening, joint velocities) around the recorded close (step 72) to see where and why the surrogate's gripper decision departs from the recorded one.

```python
e=0; r=TS_tr.run(tr['obs'][e,0], T=130); O=r['O']; A=r['ACT']; o=tr['obs'][e]; a=tr['actions'][e]
print('  t | REC eefz  dxy   a7   fing  |v|n   a1   a3 | SUR eefz  dxy   a7   fing  |v|n   a1   a3')
for t in range(40,100,3):
    dr=np.linalg.norm(o[t,49:51]-o[t,7:9]); ds=np.linalg.norm(O[t,49:51]-O[t,7:9])
    print(f"{t:3d} | {o[t,51]:.3f} {dr:.3f} {a[t,7]:+.2f} {o[t,60]:.4f} {np.linalg.norm(o[t,35:42]/sig[35:42]):.2f} {a[t,1]:+.1f} {a[t,3]:+.1f} | {O[t,51]:.3f} {ds:.3f} {A[t,7]:+.2f} {O[t,60]:.4f} {np.linalg.norm(O[t,35:42]/sig[35:42]):.2f} {A[t,1]:+.1f} {A[t,3]:+.1f}")
```