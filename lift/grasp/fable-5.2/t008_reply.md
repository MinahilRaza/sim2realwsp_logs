HYPOTHESIS: the cube is about three times heavier in the target environment, so holding it loads joints 1, 3 and 5 beyond what the policy's hold actions counter (arm sag and faster creep in the grip), and during grasping the heavy cube is not pushed into alignment by the fingers, which leaves the policy in stuck states it never met in training.

The response model confirms an extra payload: fitted on free motion, it has zero residual in free motion in both environments, but in the hold the residual load in action units is +0.072 vs +0.022 on joint 1 (3.2x), -0.044 vs -0.018 on joint 3 (2.4x) and -0.029 vs -0.006 on joint 5 (about 5x, noisy), while joints 0, 2, 4, 6 are unchanged (ratios 0.95, 0.68, 0.98, 1.05). Only the gravity-loaded joints change, which points to cube mass and not friction. However a load of 0.07 action units cannot by itself stop a lift commanded at a1 = -1, so the three failures need a second look: in each, the policy seems to stop commanding a lift after an unusual grasp. I will now inspect episodes 6, 15 and 16 in the target around the stall: cube tilt from the quaternion, the cube position relative to the gripper in all three axes, each finger's position separately, and mean (cycle-averaged) arm actions, against the training twins. If the mean lift command is near zero while the cube is tilted or off-centre, the stall is a policy state problem triggered by the heavy cube; if the mean command is strongly upward and the arm still does not rise, it is a pure force limit.

```python
def tilt_deg(q):
    # q = (x, y, z, w); angle between cube body z axis and world z
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    zz = 1 - 2 * (x * x + y * y)
    return np.degrees(np.arccos(np.clip(zz, -1, 1)))

def yaw_deg(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

def stall_detail(O, A, R, e, steps, tag):
    print(f'--- {tag} ep {e}')
    print(' step | cube xyz              | tilt  yaw   | g2c xyz                 | fingers        | eef z  | mean a1 a3 a5 (5-step) | a7 mean | rew')
    for s in steps:
        o = O[e, s]
        am = A[e, max(s-2, 0):s+3].mean(axis=0)
        print(f' {s:4d} | {o[0]:+.4f} {o[1]:+.4f} {o[2]:.4f} | {tilt_deg(o[3:7]):5.1f} {yaw_deg(o[3:7]):+6.1f} | {o[7]:+.4f} {o[8]:+.4f} {o[9]:+.4f} | {o[56]:.4f} {o[57]:+.4f} | {o[47]:.4f} | {am[1]:+.3f} {am[3]:+.3f} {am[5]:+.3f} | {am[7]:+.2f} | {R[e,s]:.3f}')

steps = [80, 84, 88, 92, 96, 100, 104, 108, 112, 116, 120, 130, 150, 200, 300, 400, 499]
stall_detail(Go, Ga, Gr, 6, steps, 'TARGET')
stall_detail(To, Ta, Tr, 6, steps, 'TRAIN ')
stall_detail(Go, Ga, Gr, 16, steps, 'TARGET')
stall_detail(Go, Ga, Gr, 15, steps, 'TARGET')
```