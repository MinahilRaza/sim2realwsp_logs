HYPOTHESIS: unknown yet — target dynamics differ subtly (handle turns more slowly, eef ends slightly farther from handle, fingers open wider at the end), suggesting a change in handle/latch or gripper contact physics.

The target success is 85% (failures in episodes 1, 5, 14; ep 9 succeeded only very late) versus 94% on training; initial observations are identical for matched episodes, so the divergence comes from dynamics. Averages show the handle angle grows a bit slower in target (0.20 vs 0.26 rad at step 75), the eef–handle distance is slightly larger, and gripper_qpos ends larger (fingers more open / or different gripper geometry). I will now locate the first timestep at which matched trajectories diverge and which observation fields diverge first — that pinpoints the changed physics (e.g. gripper finger dynamics, handle stiffness, door friction). Then I'll look in detail at the three failing target episodes versus their successful training twins.

```python
# first divergence per matched episode, field-wise
names = list(F.keys())
for e in range(20):
    diff = np.abs(otr[e] - otg[e])  # [500,64]
    t0 = np.argmax(diff.max(1) > 1e-6)
    top = [(n, diff[t0, F[n]].max().round(5)) for n in names if diff[t0, F[n]].max() > 1e-6]
    adiff = np.abs(atr[e] - atg[e]).max(1)
    ta = np.argmax(adiff > 1e-6)
    print(e, 'first obs div t=', t0, 'act div t=', ta, 'succ tr/tg', int(tr['success'][e]), int(tg['success'][e]), top[:4])
```