HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm (2-step dead time + half stiffness) responds with only ≈0.62× the velocity for the same commands, so the cue fires too early and the coordination breaks.

The task surrogate reproduces the grasp timing (median grasp step 85 vs 74 recorded in training, 141 vs 140 in the target) and the ordering between environments (58% vs 10% success), but it is pessimistic in both: in training 88% grasp yet only 59% lift, which does not match the recordings (93% → 87%), so something after the grasp is mis-modelled (my collision flag is also meaningless and I will drop it). I will inspect a surrogate training episode that grasps but never lifts — gripper command, finger state, hand height and joint actions after the grasp — to find the mis-modelled quantity.

```python
d=sur[(sur.env=='train')&(sur.grasp>=0)&(sur.lift<0)]; print('train grasp-but-no-lift episodes:', list(d.ep[:10]))
e=int(d.ep.iloc[0]); r=TS_tr.run(tr['obs'][e,0], T=200); O=r['O']; A=r['ACT']; tgp=r['first'][1]
print('ep',e,'surrogate grasp at',tgp,'recorded grasp at',tr['phase_first_step'][e,1],'rec lift', tr['phase_first_step'][e,2])
for t in range(tgp-4, min(tgp+40,200), 3):
    print(f"t={t} a={np.round(A[t,:7],1)} g={A[t,7]:+.1f} f={O[t,60]:.4f} fv={O[t,62]:+.3f} eefz={O[t,51]:.3f} milkz={O[t,9]:.3f} rel={np.round(O[t,0:3],3)} v={np.round(O[t,35:42],2)}")
o=tr['obs'][e]; a=tr['actions'][e]; tg0=tr['phase_first_step'][e,1]
print('RECORDED after grasp:')
for t in range(tg0-4, tg0+40, 3):
    print(f"t={t} a={np.round(a[t,:7],1)} g={a[t,7]:+.1f} f={o[t,60]:.4f} fv={o[t,62]:+.3f} eefz={o[t,51]:.3f} milkz={o[t,9]:.3f} rel={np.round(o[t,0:3],3)} v={np.round(o[t,35:42],2)}")
```