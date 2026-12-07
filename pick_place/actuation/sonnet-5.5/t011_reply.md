HYPOTHESIS: the delayed and weaker target dynamics alter the velocity and acceleration signals the policy relies on. Rescaling those inputs fixes the early close, but several failures occur at later stages (lift, carry, place), so there is probably more than one pathway involved.

Scaling the velocity input by about 1.4 cuts premature closing at 10-25 cm from 28% and 14% to 16% and 6-9%, matching or beating training (17%, 10%). So velocity misreading explains part of the problem. Failures in the target also occur after grasp: episodes 1, 9 and 10 grasp but never lift, 5 and 13 do not carry, and 19 does not place. I will look at what happens in those post-grasp failures: the gripper command, finger width, hand and carton heights, and the arm actions, compared with the matched training episode.

```python
import numpy as np
def summ2(O, A, ep, steps, tag):
    ee=O[ep,:,49:52]; mk=O[ep,:,7:10]; gq=O[ep,:,60]-O[ep,:,61]
    print(tag,'ep',ep)
    print("  t   dist  milkz  eef_z  eef_xy          gripW  a7    |a_arm|  milk_xy")
    for t in steps:
        print(f"{t:4d} {np.linalg.norm(ee[t]-mk[t]):.3f} {mk[t,2]:.3f} {ee[t,2]:.3f} ({ee[t,0]:+.2f},{ee[t,1]:+.2f}) {gq[t]:.4f} {A[ep,t,7]:+.2f}  {np.abs(A[ep,t,:7]).mean():.2f}   ({mk[t,0]:+.2f},{mk[t,1]:+.2f})")
summ2(O_tg,A_tg,9,list(range(80,200,8)),'TARGET')
summ2(O_trall,A_trall,9,list(range(60,140,8)),'TRAIN')
summ2(O_tg,A_tg,13,list(range(130,300,10)),'TARGET')
summ2(O_trall,A_trall,13,list(range(90,170,10)),'TRAIN')
```