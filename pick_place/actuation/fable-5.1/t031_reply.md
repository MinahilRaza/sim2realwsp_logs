HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm (2-step dead time + half stiffness) responds with only ≈0.62× the velocity for the same commands, so the cue fires too early and the coordination breaks.

The path error dropped to 1.0–1.6 cm, but the surrogate's training approach still closes late (median step 102 vs 75) and the hand ends below the carton centre because the surrogate has no contact/grasp signal (in the recordings the policy switches to lifting right after the fingers touch the carton). Before adding a grasp model, I need to understand the early divergence in episode 2 (surrogate joint-1 velocity 0.03 vs 0.15 at step 4): I will print the first steps of recorded vs surrogate actions and velocities to see whether the plant or the policy's reaction differs.

```python
e=2; O1,A1,E1 = S_tr.run(tr['obs'][e,0], T=40); o=tr['obs'][e]; a=tr['actions'][e]
for t in range(0,10):
    print(f"t={t} rec a={np.round(a[t,:8],1)} v={np.round(o[t,35:42],3)} | sur a={np.round(A1[t,:8],1)} v={np.round(O1[t,35:42],3)}")
# plant check: what does the AB model predict for v[1] given a[0] (rec) ?
print('AB_tr pred v[1] from rec a[0]:', np.round(AB_tr[:,1]*a[0,:7],3), 'recorded v[1]', np.round(o[1,35:42],3))
```