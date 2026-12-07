HYPOTHESIS: The target gripper actuates ~3.3x slower (finger command integrator step 0.06 instead of 0.2), so the arm starts lifting about 5 steps after the close command whether or not the fingers have arrived; the still-open fingers then drag and tip the carton, and at release the late opening carries the carton past its compartment.

Seeds 0 and 18 confirm the mechanism step by step. In training the opening falls from 80 to about 53 mm in 6 steps and the pads touch as the arm reverses (a1 flips sign about 5-6 steps after the close command). In the target the same close command at the same step leaves the opening at 71 mm when the arm reverses, and the fingers reach 52 mm about 8-10 steps later, by which time the hand has risen and shifted sideways and the carton is tilted to 13-20 degrees and then knocked flat. Seed 14 in training also shows the width regulator at work (a7 alternates sign and the opening oscillates 51-78 mm), and in the target it settles smoothly near 56 mm, yet that episode still failed, so I need to see why before relying on pre-closing alone. I will print the remaining part of seed 14 and the other pre-closed failures (seeds 9, 10, 21, 22) compactly. If pre-closing to about 56 mm is sufficient, these failures should have another cause visible in the traces (for example the regulator re-opening just before the final close).

```python
def compact(d, e, t0, t1, step=2):
    df = series(d, e, t0, t1, step)
    return df[['t','a7','width','eefz','milkz','tilt','ry','rz','a1','grasp']].round(1).to_string(index=False)
for seed, (a, b) in {14: (80, 124), 10: (50, 92), 21: (40, 86), 22: (56, 110), 9: (54, 96)}.items():
    etg = int(np.where(tg['seed'] == seed)[0][0])
    print(f'=== seed {seed} TARGET ==='); print(compact(tg, etg, a, b))
```