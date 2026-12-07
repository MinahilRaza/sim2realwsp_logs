HYPOTHESIS: the larger cube leaves the policy's inputs outside the range it was trained on. The cube z reading is 3.5 mm too high at rest and the closed-finger width is 8 mm too wide, so the policy's gripper timing and grip strength are slightly off. That occasionally closes the gripper before the hand has reached the cube, or lets the cube slip while holding.

The mean arm commands in the hold phase are much larger in the target (joint 2: -0.118, joint 4: +0.058, joint 6: +0.064) than in training (-0.028, 0.007, 0.012), while the arm does not move. Joint friction or a deadband is the likely reason, so the hand's resting place is set by the end of the lift phase. Now I'll look at what happens around the grasp and lift (t = 70-140) in the failed and marginal target episodes (2, 10, 15, 1, 3), compared with the matched training episodes.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def tl(e, ts):
    print(f'=== ep {e}: t | TR: cz eefz g2c(xyz) w a_grip | TG: cz eefz g2c(xyz) w a_grip')
    for t in ts:
        print(t, '| %.3f %.3f %s %.3f %+.2f | %.3f %.3f %s %.3f %+.2f' % (
            o_tr[e,t,2], o_tr[e,t,47], o_tr[e,t,7:10], o_tr[e,t,56]-o_tr[e,t,57], a_tr[e,t,7],
            o_tg[e,t,2], o_tg[e,t,47], o_tg[e,t,7:10], o_tg[e,t,56]-o_tg[e,t,57], a_tg[e,t,7]))
tl(10, list(range(78,130,4)))
tl(15, list(range(80,130,4)))
tl(3, list(range(80,140,5)))
```