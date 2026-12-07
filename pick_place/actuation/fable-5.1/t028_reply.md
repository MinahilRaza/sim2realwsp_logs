HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm (2-step dead time + half stiffness) responds with only ≈0.62× the velocity for the same commands, so the cue fires too early and the coordination breaks.

The surrogate still deviates in training (close at median step 104 vs 75, and the hand descends below the carton centre since there is no contact model), so I need to find where the closed loop departs from the recording before trusting it for comparisons. I will trace episode 2 (training plant) step by step — recorded vs surrogate eef height, horizontal offset, joint velocities and the key joint actions — to see whether the divergence comes from the plant (velocities differ for the same actions) or from the policy reacting to small observation differences (chattering amplification), and I will also test re-initialising the surrogate from a recorded mid-approach state.

```python
e=2
O1,A1,E1 = S_tr.run(tr['obs'][e,0], T=100)
o=tr['obs'][e]; a=tr['actions'][e]
print(' t | rec eefz dxy  v1    v3   a1   a3  a7 fing | sur eefz dxy  v1    v3   a1   a3  a7 fing')
for t in range(0,60,4):
    dxy_r=np.linalg.norm(o[t,49:51]-o[t,7:9]); dxy_s=np.linalg.norm(E1[t,:2]-o[t,7:9])
    print(f"{t:3d} | {o[t,51]:.3f} {dxy_r:.3f} {o[t,36]:+.3f} {o[t,38]:+.3f} {a[t,1]:+.1f} {a[t,3]:+.1f} {a[t,7]:+.1f} {o[t,60]:.3f} | {E1[t,2]:.3f} {dxy_s:.3f} {O1[t,36]:+.3f} {O1[t,38]:+.3f} {A1[t,1]:+.1f} {A1[t,3]:+.1f} {A1[t,7]:+.1f} {O1[t,60]:.3f}")
# per-field obs discrepancy at t=10,20,30 (normalised units)
for t in [5,10,20,30]:
    dn = (O1[t]-o[t])/sig
    top = np.argsort(-np.abs(dn))[:6]
    print('t',t,'largest normalised obs diffs:', [(field_of(i), int(i), round(float(dn[i]),2)) for i in top])
```