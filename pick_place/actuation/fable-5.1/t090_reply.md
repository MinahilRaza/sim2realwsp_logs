HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay), so the arm runs at ~0.72× speed; the policy reads joint velocity as a progress/phase cue for both its gripper and arm commands, so in the target it mis-times the grasp (fingers pre-close too early and too far, toppling or missing the carton) and commands the arm as if it were at a different point in the sequence.

The matched-neighbour test supports the full rescale rather than a gripper-only edit: on 1151 well-matched clean target approach states the edited joint commands are closer to the actions the policy takes at the same geometry in training (mean |Δ| 0.357 vs 0.446, better in 20/20 episodes), and the gripper sign agrees with the training-neighbour majority 94% of the time vs 76% for the original; among the scales compared (1.2, 1.39, 1.6, 2.0) the physically measured 1.39 gives the smallest joint error and near-full gripper agreement, so I keep it. Next I need to check whether the target has a second failure mode after the grasp (slower lift/carry, slipping, release outside the compartment), since 6 of the 9 target failures did eventually register a grasp; I will list, for each target episode, the phase timeline, whether the grasp was lost, and the final carton position relative to the compartment. If post-grasp failures are just late consequences of the botched approach (carton displaced/tilted), the approach fix covers them; if the carry/place itself fails in the target, I need a separate fix for that phase.

```python
pn = list(tg['phase_names']); print(pn)
comp = lambda p: (-0.095<=p[0]<=0.10) and (0.035<=p[1]<=0.28)
print('ep succ | first: reach grasp lift carry place backoff | grasp steps total | grasp onsets | tilt@grasp | final milk xyz | in comp | final grip dist | final gripq')
for e in range(20):
    ph = tg['phases'][e]; o = tg['obs'][e]
    fs = tg['phase_first_step'][e]
    g = ph[:,1]; onsets = int(((g[1:]==1)&(g[:-1]==0)).sum())
    # tilt: carton quat -> angle of carton z axis from vertical
    q = o[:,10:14]; x,y,z,w = q.T
    zz = 1-2*(x*x+y*y)   # z component of rotated z-axis
    tilt_at_grasp = np.degrees(np.arccos(np.clip(zz[fs[1]],-1,1))) if fs[1]>=0 else np.nan
    final = o[-1,7:10]; gd = np.linalg.norm(o[-1,49:52]-o[-1,7:10])
    print(f"ep{e:2d} {int(tg['success'][e])} | {fs[0]:4d} {fs[1]:4d} {fs[2]:4d} {fs[3]:4d} {fs[4]:4d} {fs[5]:4d} | {g.sum():4d} | {onsets:2d} | {tilt_at_grasp:5.1f} | {final.round(3)} | {comp(final)} | {gd:.3f} | {o[-1,60]:.3f}")
print('\nTRAIN failures for comparison:')
for e in np.where(~tr['success'])[0]:
    ph = tr['phases'][e]; o = tr['obs'][e]; fs = tr['phase_first_step'][e]; g=ph[:,1]
    final=o[-1,7:10]
    print(f"ep{e:2d} | {fs} | grasp steps {g.sum()} onsets {int(((g[1:]==1)&(g[:-1]==0)).sum())} | final {final.round(3)} in comp {comp(final)} | gripdist {np.linalg.norm(o[-1,49:52]-o[-1,7:10]):.3f}")
```