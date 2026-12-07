HYPOTHESIS: In the target the policy gets stuck in frozen "held but not lifted" states (tilted cube, fingers closed, arm at rest) that do not persist in training, and the frozen output is driven by an input the policy reads wrongly, such as the cube tilt or the joint_vel/joint_acc contact signals.

Run 87 killed the gripper-dip branch. Before every drop, the integrated command c was at 0.8 or higher, and successful holds have the same 0.8 dips, so the squeeze command is not the problem. Run 80 gave a different signal: the target has 922 steps in persistent states (eps 6, 16, 18) while the training rollouts have none under the same condition. Those are states where the policy is idle, with the cube on the table and the fingers closed on it. I will now take those frozen target steps, compute the policy's arm and gripper actions, and compare them with the actions of a normal lift (training clean grasps, from close onset plus 8 until lift onset). Then I run counterfactual forward passes on the frozen steps: cube tilt (quat x, y) set to upright, joint_acc zeroed, joint_vel zeroed, gripper_qvel zeroed. The input whose removal restores the normal lift action direction is the cause. If no single input does, the freeze is a joint-state fixed point.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
W = current_weights()
def act(O): return policy_act(W, O)
# frozen target steps in eps 6,16,18
fr = []
for e in (6, 16, 18):
    O = TG_O[e]; A = TG_A[e]
    cz = O[:, 2]
    fs = (O[:, F['gripper_qpos']][:, 0] - O[:, F['gripper_qpos']][:, 1]) * 1000
    gz = (O[:, 9])  # gripper_to_cube z?  check sign below
    armmag = np.abs(A[:, :7]).mean(1)
    for t in range(150, 500):
        if cz[t] < 0.835 and fs[t] < 62 and armmag[t] < 0.15 and A[t, 7] > 0:
            fr.append((e, t))
print("frozen steps by ep:", {e: sum(1 for x in fr if x[0] == e) for e in (6, 16, 18)})
O_fr = np.array([TG_O[e, t] for e, t in fr]); A_fr = np.array([TG_A[e, t] for e, t in fr])
print("recorded action at frozen steps: arm mean |a|", np.abs(A_fr[:, :7]).mean(), " a7 mean", A_fr[:, 7].mean())
# normal lift action: train episodes, steps between onset+8 and lift onset
lift_a = []
for e in range(100):
    i = np.where(TR_A[e, :, 7] > 0)[0]
    j = np.where(TR_O[e, :, 2] > 0.84)[0]
    if len(i) and len(j) and 20 < i[0] < 120 and j[0] < 140:
        s, t1 = i[0] + 8, j[0]
        if t1 > s: lift_a.append(TR_A[e, s:t1, :7].mean(0))
lift_a = np.array(lift_a); lv = lift_a.mean(0)
print("n normal lift episodes", len(lift_a), " mean lift arm action", lv, " |lv|", np.linalg.norm(lv))
def report(name, O2):
    a = act(O2)
    arm = a[:, :7].mean(0)
    cos = arm @ lv / (np.linalg.norm(arm) * np.linalg.norm(lv) + 1e-9)
    print(f"{name:28s} arm|a| {np.abs(a[:, :7]).mean():.3f}  proj on lift dir {arm @ lv / np.linalg.norm(lv):+.3f}  cos {cos:+.2f}  a7 mean {a[:, 7].mean():+.2f}")
report("original obs", O_fr)
O2 = O_fr.copy(); q = O2[:, F['cube_quat']]
qz, qw = q[:, 2], q[:, 3]; nrm = np.sqrt(qz**2 + qw**2)
O2[:, 3] = 0; O2[:, 4] = 0; O2[:, 5] = qz / nrm; O2[:, 6] = qw / nrm
report("cube_quat upright", O2)
O2 = O_fr.copy(); O2[:, F['joint_acc']] = 0; report("joint_acc=0", O2)
O2 = O_fr.copy(); O2[:, F['joint_vel']] = 0; report("joint_vel=0", O2)
O2 = O_fr.copy(); O2[:, F['gripper_qvel']] = 0; report("gripper_qvel=0", O2)
O2 = O_fr.copy(); O2[:, F['joint_acc']] = 0; O2[:, F['joint_vel']] = 0; report("acc=vel=0", O2)
print("gripper_to_cube at frozen steps (mean, cm):", O_fr[:, F['gripper_to_cube_pos']].mean(0) * 100)
```