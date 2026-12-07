HYPOTHESIS: the policy has inherent recovery deadlocks after losing the cube (either "fingers closed, keep closing, hover ~5 cm above the cube" or "fingers open, hover ~5 cm above without descending"); the target's stiff, non-impaling contact makes cube loss and wedged grasps much more frequent, so these deadlocks dominate target failures.

All 9 training failures lifted the cube, lost it, and then ended in a static deadlock: 4 with fully closed fingers at d ≈ 4–5 cm (identical to target ep15), 2 with open fingers hovering at eef z ≈ 0.87 above the cube (never descending), 3 still dithering. So the target failures are the training failure modes made more frequent. To design a recovery fix I must understand what blocks the re-approach in the open-finger hover (ep84/86): I will compare the hover state with a normal approach state at the same gripper height (same episode, step ~60) field by field, and run counterfactuals that substitute single fields (cube quat, eef quat/site quat, joint pos triplet, finger state, velocities) from the normal approach state into the hover state to see which input makes the policy stop descending.

```python
i=84; O=otr[i]; A=A_tr[i]
# find approach step with similar eef z
zs = O[:,47]; t_app = np.argmin(np.abs(zs[20:90]-O[499,47]))+20
oh = O[499]; oa = O[t_app]
print(f'ep84 hover t=499: eef z {oh[47]:.3f} d {np.linalg.norm(oh[7:10]):.3f} act {A[499].round(2)}')
print(f'ep84 approach t={t_app}: eef z {oa[47]:.3f} d {np.linalg.norm(oa[7:10]):.3f} act {A[t_app].round(2)}')
for k,v in OBS_FIELDS.items(): print(f'  {k:20s} hover {oh[v].round(3)}  approach {oa[v].round(3)}')
print('counterfactual: hover state with field replaced by approach value -> action')
for k,v in OBS_FIELDS.items():
    o=oh.copy(); o[v]=oa[v]; print(f'  {k:20s} ->', act(o)[0].round(2))
o=oh.copy(); o[10:31]=oa[10:31]; print('  joint pos+cos+sin    ->', act(o)[0].round(2))
o=oh.copy(); o[48:56]=oa[48:56]; print('  eef quat both        ->', act(o)[0].round(2))
o=oh.copy(); o[31:45]=0; print('  zero vel/acc         ->', act(o)[0].round(2))
```