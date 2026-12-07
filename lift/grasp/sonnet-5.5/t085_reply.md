HYPOTHESIS: The target difference starts at finger-cube contact roughly 4-6 steps after close onset, in the finger velocity signals (cube friction, stiffness or mass), and then propagates into joint_vel/joint_acc and the policy's actions.

Run 83 showed that nothing differs before close onset. The first signal to diverge is gripper_qvel, which jumps from 0.04 sigma to 0.14 sigma at +4 steps and 0.47 sigma at +6 steps. Joint_vel and joint_acc follow at +4 to +8 steps, and the actions diverge after that. So the target change is in the finger/cube contact event itself, not the approach. Now I need the signed picture, in physical units. I will print train and target finger positions and velocities for each finger at offsets 0 to 14 steps after onset, averaged over the 18 regular episodes (excluding 6 and 15 where onset is 0). If the target fingers decelerate faster or slower at contact, or stop at a different opening, that distinguishes cube stiffness, friction and mass effects.

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)
F = OBS_FIELDS
reg = [e for e in range(20) if e not in (6, 15)]
gq, gv = F['gripper_qpos'], F['gripper_qvel']
print("offset | qpos0 tr tg | qpos1 tr tg | qvel0 tr tg | qvel1 tr tg   (mm, mm/s) ")
for o in range(0, 16):
    r = []
    for sl, scale in ((gq, 1000.0), (gv, 1000.0)):
        for k in (0, 1):
            a = np.mean([TR_O[e, onset[e]+o, sl][k] for e in reg]) * scale
            b = np.mean([TG_O[e, onset[e]+o, sl][k] for e in reg]) * scale
            r += [a, b]
    print(o, np.array(r))
# per-episode finger-width trajectory difference at +8, +12 (mm) and a7 at those steps
print("per-episode fs (mm) at +6,+8,+10,+14 train | target")
for e in reg:
    o = onset[e]
    fs = lambda O, t: (O[e, t, gq][0] - O[e, t, gq][1]) * 1000
    print(e, [round(fs(TR_O, o+k), 1) for k in (6, 8, 10, 14)], [round(fs(TG_O, o+k), 1) for k in (6, 8, 10, 14)])
```