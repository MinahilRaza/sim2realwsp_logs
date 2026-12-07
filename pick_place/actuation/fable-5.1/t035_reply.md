HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm (2-step dead time + half stiffness) responds with only ≈0.62× the velocity for the same commands, so the cue fires too early and the coordination breaks.

The surrogate's pessimism comes from a later close decision (the hand is ~2–4 cm lower when it closes than in the recording), after which the policy does not recognise the low grasp and never lifts; so some observation field in the surrogate differs from reality in a way that delays the gripper decision. I will diagnose this with a field-swap experiment on matched states (recorded step of the sustained close vs the surrogate step at the same hand height): swapping one observation field group at a time from the recorded into the surrogate observation and seeing which group flips the gripper command identifies the mis-modelled or decision-critical fields.

```python
e=1; r=TS_tr.run(tr['obs'][e,0], T=160); O=r['O']; A=r['ACT']
tc = int(dtr.t_close[e]); zc = tr['obs'][e,tc,51]
ts = int(np.argmin(np.abs(O[:130,51]-zc)))
print('recorded close at t=%d eefz=%.3f a7=%.2f | surrogate same height at t=%d eefz=%.3f a7=%.2f'%(tc, zc, tr['actions'][e,tc,7], ts, O[ts,51], A[ts,7]))
orec = tr['obs'][e,tc]; osur = O[ts]
print('fields with largest normalised diff:', [(field_of(i), int(i), round(float(((osur-orec)/sig)[i]),2)) for i in np.argsort(-np.abs((osur-orec)/sig))[:8]])
for n,s in OBS_FIELDS.items():
    o2 = osur.copy(); o2[s]=orec[s]
    o3 = orec.copy(); o3[s]=osur[s]
    print(f"{n:18s} sur<-rec a7={policy_act(W,o2[None])[0,7]:+.2f}   rec<-sur a7={policy_act(W,o3[None])[0,7]:+.2f}")
print('rec v', np.round(orec[35:42],3)); print('sur v', np.round(osur[35:42],3))
print('rec acc', np.round(orec[42:49],2)); print('sur acc', np.round(osur[42:49],2))
print('rec grip', np.round(orec[60:64],3), 'sur grip', np.round(osur[60:64],3))
```