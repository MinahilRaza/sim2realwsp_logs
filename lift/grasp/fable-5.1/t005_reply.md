HYPOTHESIS: the target environment changes the cube–gripper interaction at the grasp (the fingers stop closing at a wider opening and the grasp-contact reward is absent while lifting), suggesting a different cube physics (e.g. mass/friction/size) or gripper force, so the grasp is less secure and sometimes slips.

In ep0 the trajectories match until the fingers close on the cube (~step 96–100); in the target the fingers stop at g0=0.0280 instead of 0.0270 and never squeeze further (training drifts to 0.023), and the per-step reward at steps 100–104 is 0.388 (reach only) instead of 0.502 (reach + grasp bonus), so the "both pads touch" test fails in the target even though the cube is lifted. I will now examine the three failing target episodes (6, 15, 16) and ep18 around the grasp: finger positions, grasp bonus, cube z, and whether the cube slips out after lift or is never lifted, to determine the physical change.

```python
def grasp_bonus(R, i):
    O = R['obs'][i]; r = R['rewards'][i]
    d = np.linalg.norm(O[:,7:10], axis=1); reach = 1-np.tanh(10*d)
    lifted = O[:,2] > 0.84  # approx (before action; rewards after step) - use is_success instead
    return r*2.25 - reach
for i in [6, 15, 16]:
    for name, R in [('TRAIN', tr), ('TARGET', tg)]:
        O = R['obs'][i]
        gb = grasp_bonus(R, i)
        print(f'ep{i} {name} succ={R["success"][i]} ret={R["episode_return"][i]:.0f}')
        steps = list(range(76, 200, 6))
        df = timeline(R, i, steps); df['gb'] = gb[steps].round(2); df['succ'] = R['is_success'][i][steps].astype(int)
        print(df.to_string(index=False))
```