HYPOTHESIS: unknown (dynamics differ; the divergence appears at a single step where all fields change together, suggesting a contact event that plays out differently)

In the target, episodes 2-5 turn the handle only to ~0.9-1.1 rad (not the ~1.57 rad reached in training) and the door barely opens; the target arm also ends up farther from the handle (min distance 0.015-0.024 vs 0.007-0.016). The divergence step coincides for all fields, which is suspicious: door_pos should not change unless the door moves, so I need to check the magnitude of the diffs at the first divergent step (maybe a contact event, or a tiny perturbation that all fields share). I will print per-field diff magnitudes at and after the divergence step, and plot handle_qpos/hinge/dist over time for several matched pairs to see the phase structure.

```python
e=0
for t in [18,19,20,21,25,30,40,60]:
    print(t, {k: float(np.abs(o_tr[e,t,s]-o_tg[e,t,s]).max()) for k,s in OBS_FIELDS.items() if np.abs(o_tr[e,t,s]-o_tg[e,t,s]).max()>1e-9})
```