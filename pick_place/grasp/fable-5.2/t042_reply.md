HYPOTHESIS: The target gripper actuates ~3.3x slower (finger command integrator step 0.06 instead of 0.2), so the arm lifts before the fingers have closed on the carton (most failures) and the late release carries the carton past its compartment (seeds 4, 17); the gripper command must anticipate by roughly 8-12 steps.

The event table shows that in the failing target episodes the fingers end up fully closed on nothing (minimum opening 2-11 mm), whereas in successes they stop at 36-50 mm on the carton. However, my simple "lift onset" marker gives similar openings for successes and failures, so that marker is too coarse to separate them. I need the step-by-step picture around the grasp for matched train/target episodes: finger opening, hand height, carton height, carton tilt and the carton position in the gripper frame. That will show exactly how far the hand has risen when the fingers reach carton width in each environment, which is the quantity the fix must restore. If the hypothesis holds, in target failures the hand should already have risen several centimetres (or the carton tipped) when the opening reaches about 50 mm, whereas in training it has barely moved.

```python
def series(d, e, t0, t1, step=2):
    o = d['obs'][e]
    _, _, _, _, h1, out = fwd(W, o)
    pre = h1 @ W['W2'].T + W['b2']
    width = 1000*(o[:, 60] - o[:, 61])
    q = o[:, 10:14]
    tilt = np.degrees(2*np.arcsin(np.clip(np.sqrt(q[:, 0]**2 + q[:, 1]**2), 0, 1)))
    df = pd.DataFrame(dict(t=np.arange(500), a7=pre[:, 7], width=width, eefz=1000*o[:, 51], milkz=1000*o[:, 9], tilt=tilt,
                           rx=1000*o[:, 0], ry=1000*o[:, 1], rz=1000*o[:, 2],
                           a1=pre[:, 1], a3=pre[:, 3], grasp=d['phases'][e, :, 1].astype(int)))
    return df.iloc[t0:t1:step]
for seed in [0, 18, 14]:
    etr = int(np.where(tr['seed'] == seed)[0][0]); etg = int(np.where(tg['seed'] == seed)[0][0])
    print(f'\n=== seed {seed} TRAIN ==='); print(series(tr, etr, 66, 100).round(1).to_string(index=False))
    print(f'=== seed {seed} TARGET ==='); print(series(tg, etg, 66, 104).round(1).to_string(index=False))
```