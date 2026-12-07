HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

`model_rollout_pj` takes per-joint (kp, kd) arrays for both robots. `P0` exists as a 7×2 array, but `P1` does not, and I do not remember which environment `P0` was fitted on. I will print `P0`, and the `fits`/`kds`/`kps` variables left over from the earlier fitting runs, to recover the per-joint parameters fitted for robot0 in training and target and for robot1. Then I will measure per-step error growth from step 0 with the uniform and per-joint target models. If the per-joint target fit keeps the error clearly below the 2.5-3 cm plant gap for about 10-15 steps, the model is usable for short-horizon candidate comparison.

```python
print('P0\n', np.round(P0, 2))
for nm_ in ['fits', 'kds', 'kps', 'P', 'Pt', 'PJ']:
    val = globals().get(nm_)
    if isinstance(val, dict):
        print(nm_, 'dict keys', list(val.keys())[:12])
        for k_, v_ in list(val.items())[:6]:
            print('   ', k_, np.round(np.asarray(v_, dtype=float), 2) if np.size(v_) < 40 else np.shape(v_))
    else:
        try:
            print(nm_, np.shape(val), np.round(np.asarray(val, dtype=float), 2) if np.size(val) < 40 else '')
        except Exception as ex:
            print(nm_, type(val), ex)
```