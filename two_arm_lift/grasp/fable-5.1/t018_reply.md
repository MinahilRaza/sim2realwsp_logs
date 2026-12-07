HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input, plus arm-progress/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so the lift starts ~5 steps before contact; scaling the perceived robot0 finger velocity recalibrates the detector (k=2 faithful, k=3 over-corrects to also beat the time cue).

The side effects grow with k mostly in the approach phase (30-43% of approach steps change by >0.3 in some component, mean shift in robot0 joint-2 action −0.1…−0.3), while closing/hold phases change little and gripper sign flips are rare (<1%). I need to know whether these approach changes are confined to the first ~15 steps when the fingers are opening fast (where the perceived velocity is amplified) and whether they would alter the reach. I will tabulate |Δa| by step index (0-45) for the training set at k = 2 and 3, and check the per-component shift direction in the opening steps versus later approach steps. If changes are concentrated in the opening steps and the later approach is unaffected, the reach (a feedback motion towards the handle) should be robust.

```python
for k in [2.0,3.0]:
    Wk=edit_qvel(k); Aktr=act(Wk,tr['obs'].reshape(-1,119)).reshape(100,500,16); d=Aktr-A0tr
    print(f'--- k={k}: step | mean|da| (all comps) | mean qvel0 | mean da r0j0..r0j6 | frac any|da|>0.3')
    for t in list(range(0,16))+[18,20,25,30,35,40,45]:
        print(f'{t:3d} | {np.abs(d[:,t]).mean():.3f} | {fld(tr["obs"],"robot0_gripper_qvel")[:,t,0].mean():7.4f} | {np.round(d[:,t,:7].mean(0),2)} | {(np.abs(d[:,t]).max(-1)>0.3).mean():.2f}')
# How does the approach differ between train and target in steps 0-30 anyway (orig policy)? eef trajectories identical-ish?
print('target vs train eef0 pos diff (orig policy) at steps 10,20,30 (mean over matched eps):')
for t in [10,20,30,40]:
    dd=[np.linalg.norm(fld(tg['obs'][j],'robot0_eef_pos')[t]-fld(tr['obs'][s],'robot0_eef_pos')[t]) for j,s in enumerate(seeds_tg)]
    print(t, np.round(np.mean(dd),4), np.round(np.max(dd),4))
```