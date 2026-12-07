HYPOTHESIS: In the target the fingers end up about 1 mm wider on the same cube (a weaker or less well-aligned squeeze), so marginal grasps slip. I need to know whether this is a cube misalignment effect or a lower normal force.

Run 84 showed that the target and training finger trajectories are the same until contact. After contact the target fingers settle wider in 10 of 12 regular grasps, by 0.5 to 1.4 mm (for example ep 12: 40.6 vs 42.0, ep 2: 47.5 vs 49.1, ep 13: 46.1 vs 47.3). The training fingers close to about the cube width (minimum around 40 mm for a 2 cm half-side cube), so there is little room for compression. The extra width in the target therefore looks like the cube being less aligned with the pads (a yawed cube is wider), or like the fingers pressing less. To separate these, I will compute the cube yaw relative to the gripper (modulo 90 degrees) and the finger opening 25 steps after onset for both environments. If the target cube is systematically more misaligned, the pad-torque alignment is weaker; if yaw is the same but the opening is wider, the squeeze itself is weaker.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
F = OBS_FIELDS
def yaw_from_quat(q):  # q = x,y,z,w
    x, y, z, w = q[...,0], q[...,1], q[...,2], q[...,3]
    return np.degrees(np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))
def wrap90(a):
    return (a + 45.0) % 90.0 - 45.0
def tilt_deg(q):
    x, y, z, w = q[...,0], q[...,1], q[...,2], q[...,3]
    zz = 1 - 2*(x*x + y*y)   # z-axis of cube dotted with world z
    return np.degrees(np.arccos(np.clip(zz, -1, 1)))
cq, eq = F['cube_quat'], F['eef_quat']
gq = F['gripper_qpos']
reg = [e for e in range(20) if e not in (6, 15)]
print("ep | yawrel tr tg (deg) at onset-2, +25 | fs +25 tr tg | tilt +25 tr tg | cube xy shift (mm) tr tg")
rows = []
for e in reg:
    o = onset[e]
    r = []
    for O in (TR_O, TG_O):
        y0 = wrap90(yaw_from_quat(O[e, o-2, cq]) - yaw_from_quat(O[e, o-2, eq]))
        t = o + 25
        y1 = wrap90(yaw_from_quat(O[e, t, cq]) - yaw_from_quat(O[e, t, eq]))
        fs = (O[e, t, gq][0] - O[e, t, gq][1]) * 1000
        tl = tilt_deg(O[e, t, cq])
        dxy = np.linalg.norm(O[e, t, 0:2] - O[e, o-2, 0:2]) * 1000
        r.append((y0, y1, fs, tl, dxy))
    a, b = r
    rows.append(a + b)
    print(e, f"yaw {a[0]:6.1f}->{a[1]:6.1f} | {b[0]:6.1f}->{b[1]:6.1f} | fs {a[2]:5.1f} {b[2]:5.1f} | tilt {a[3]:5.1f} {b[3]:5.1f} | dxy {a[4]:5.1f} {b[4]:5.1f}")
rows = np.array(rows)
print("mean |yawrel +25|  tr", np.abs(rows[:,1]).mean(), " tg", np.abs(rows[:,6]).mean())
print("mean fs +25 tr", rows[:,2].mean(), " tg", rows[:,7].mean())
print("mean dxy tr", rows[:,4].mean(), " tg", rows[:,9].mean())
```