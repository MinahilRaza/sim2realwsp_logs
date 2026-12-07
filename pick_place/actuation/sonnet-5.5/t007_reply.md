HYPOTHESIS: the target environment delays both joint and gripper commands by 2 control steps and has a softer joint controller, with kp of about 20 instead of 50. That makes the arm's response slower and out of phase with the policy's feedback.

A delay of 2 steps clearly gives the best fit, with a residual of 0.0094 against about 0.024 at other lags. At that delay the coefficients match a critically damped second-order response with kp near 20. For a saturated action the maximum joint speed is about 0.005 rad per step against 0.007 in training, which fits the roughly 1.5x slower phases. The gripper also starts moving 2 steps later. I will now look at how the failures unfold: the distance from the grip site to the carton, the carton height and tilt, the finger opening and the gripper command, to see which phase breaks and why.

```python
import numpy as np
np.set_printoptions(linewidth=200, suppress=True)
def summarize(O, A, ep, steps):
    ee = O[ep,:,sl['eef_pos']].T if False else O[ep,:,49:52]
    mk = O[ep,:,7:10]
    d = np.linalg.norm(ee-mk,axis=1)
    gq = O[ep,:,60]-O[ep,:,61]
    print(f" t   dist   dxy    milkz  eef_z  gripW  a7     milk_xy  tiltq(z-comp)")
    for t in steps:
        mq = O[ep,t,10:14]
        print(f"{t:3d} {d[t]:.3f} {np.linalg.norm((ee-mk)[t,:2]):.3f} {mk[t,2]:.3f} {ee[t,2]:.3f} {gq[t]:.4f} {A[ep,t,7]:+.2f}  ({mk[t,0]:+.2f},{mk[t,1]:+.2f}) {np.round(mq,2)}")
for ep in [2,16]:
    print("TARGET ep",ep, "phases", pf_tg[ep])
    summarize(O_tg, A_tg, ep, list(range(0,260,10)))
print("TRAIN ep 2 (same start)")
summarize(O_trall, A_trall, 2, list(range(0,140,10)))
```