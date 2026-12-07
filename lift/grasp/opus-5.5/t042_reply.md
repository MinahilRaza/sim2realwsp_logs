HYPOTHESIS: The target cube is about 3x heavier. The policy's actions act effectively as torques (target = q + 0.05a under a kp = 50 impedance with gravity compensation that excludes the payload), so its learned hold and lift effort is too small. This causes slow or stalled lifts (target ep6, and the late lifts in ep0, ep8 and ep18) and sag in the grip.

The data confirms the earlier picture. Target success is 17/20 against 20/20 for the matched training episodes, and all three target failures (ep6, ep15, ep16) never lifted the cube. Target ep0, ep8 and ep18 succeeded but with lower returns (316, 319, 198 against 414 to 418 in training), which suggests delayed lifts. That fits an under-powered lift rather than late slipping, so the most important phase is the lift-off, not the long hold. The kernel state survived, including make_fixB, make_tilt, phase_eval2, sim_target and fit_model, which my notes do not describe. I will print their source so I know exactly what Fix B and tilt0 were and whether the data model can predict lift-off. Next I will measure how Fix A changes the commands during the lift-off attempts of the failing and delayed target episodes.

```python
for fn in ['make_fixA','make_fixB','make_tilt','phase_eval2','classify','sim_target','fit_model','canon_all','zero_xy']:
    try:
        print(f"===== {fn}"); print(inspect.getsource(globals()[fn]))
    except Exception as ex:
        print(fn, 'ERR', ex)
```