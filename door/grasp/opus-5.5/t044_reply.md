HYPOTHESIS: The weaker target fingers cause the approach jams in ep5, ep7, ep16 and ep9: the lever pins finger 1, and the policy keeps pushing because it reads aperture from finger 2. ep14 is possibly a separate failure in which the latch was turned by the open gripper without the lever ever sitting between the fingers.

The helpers are intact. `trace_push` gives the commanded eef displacement in the gripper frame (mm per step, scaled ×1000 in cmd_local_batch) together with the handle position in the gripper frame (`loc`, m). `side_report`, `phase_metrics` and `jam_report` give the phase-wise checks. Next I will trace train and target ep14 side by side over t36-130. That should show where the handle sits relative to the fingers when the target run stalls. I will also compute the counterfactual A1 push on the recorded target states. If ep14's handle ends up outside the finger gap, for example offset in local y beyond about 4 cm or in z (below the fingertips), then ep14 is a placement failure caused by an earlier jam/deflection. A1 would then help only if it changes the early t40-90 asymmetric window.

```python
ts = list(range(36, 131, 6))
print('TRAIN ep14 (recorded actions)'); trace_push(O, Atr, 14, ts)
print('TARGET ep14 (recorded actions)'); trace_push(Ot, Atg, 14, ts)
cA = cmd_local_batch(Ot[14, ts], act(Ot[14, ts], W_A1))
print('TARGET ep14 counterfactual A1 push:')
for k,t in enumerate(ts):
    print(f'  t{t:3d} A1 push[{cA[k,0]:+4.0f},{cA[k,1]:+4.0f},{cA[k,2]:+4.0f}]')
```