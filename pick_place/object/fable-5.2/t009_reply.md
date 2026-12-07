HYPOTHESIS: The target carton is a scaled-down carton (body origin rests 1.9 cm lower, top about 3.8 cm lower, narrower); the policy times its first closing by absolute hand height/proprioception learned for the tall carton and only weakly by the carton-relative inputs (a 2 cm change in relative z or carton z moves the gripper command by only 0.1-0.2), so it closes above the short carton's body and success depends on a fragile reopen-descend-reclose recovery.

The sensitivity test shows the policy does read relative z and carton z in the physically sensible direction (larger relative z → less closing and more descent on joints 1, 3, 5), but weakly, and it reacts strongly to finger position (fingers closing further lowers the close command, which explains the reopen when nothing is caught). To study the height dependence properly I need counterfactual observations where the hand is physically lower or higher with all inputs consistent. I will build a forward-kinematics model of the Panda from remembered DH parameters (an assumption) and calibrate/verify it against the recorded joint_pos → eef_pos/eef_quat data, fitting only the base and tool offsets of this data model. If the residual is at millimetre level I can generate consistent "hand displaced vertically" observations for probing the policy.

```python
import numpy as np
# Remembered Franka Panda modified-DH parameters (assumption, verified below against data)
DH = [(0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2), (0.0825, 0.0, np.pi / 2),
      (-0.0825, 0.384, -np.pi / 2), (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2)]
def fk_flange(q):
    """q: (N,7) -> rotation (N,3,3) and position (N,3) of link-7 frame in base frame (modified DH)."""
    q = np.atleast_2d(q); N = q.shape[0]
    T = np.tile(np.eye(4), (N, 1, 1))
    for i, (a, d, al) in enumerate(DH):
        th = q[:, i]; ct, st = np.cos(th), np.sin(th); ca, sa = np.cos(al), np.sin(al)
        A = np.zeros((N, 4, 4))
        A[:, 0, 0] = ct; A[:, 0, 1] = -st; A[:, 0, 3] = a
        A[:, 1, 0] = st * ca; A[:, 1, 1] = ct * ca; A[:, 1, 2] = -sa; A[:, 1, 3] = -d * sa
        A[:, 2, 0] = st * sa; A[:, 2, 1] = ct * sa; A[:, 2, 2] = ca; A[:, 2, 3] = d * ca
        A[:, 3, 3] = 1
        T = T @ A
    return T[:, :3, :3], T[:, :3, 3]
rng = np.random.default_rng(0)
allobs = np.concatenate([obs_tr.reshape(-1, 64), obs_tg.reshape(-1, 64)])
sel = rng.choice(len(allobs), 6000, replace=False)
Q = allobs[sel, 14:21]; P = allobs[sel, 49:52]
R7, p7 = fk_flange(Q)
# eef = base + p7 + R7 @ tool  -> linear in (base, tool)
A = np.zeros((len(sel) * 3, 6)); bvec = (P - p7).reshape(-1)
for k in range(3):
    A[k::3, k] = 1
A[:, 3:] = R7.reshape(-1, 3)
sol, res, rk, sv = np.linalg.lstsq(A, bvec, rcond=None)
base_off, tool_off = sol[:3], sol[3:]
pred = (A @ sol).reshape(-1, 3) + p7
err = pred - P
print('base offset', base_off, 'tool offset (link7 frame)', tool_off)
print('FK position residual: rms', np.sqrt((err ** 2).mean(0)), 'max', np.abs(err).max())
# orientation check: eef_quat vs R7 @ const
Re = Rot.from_quat(allobs[sel, 52:56]).as_matrix()
Rrel = np.einsum('nji,njk->nik', R7, Re)  # R7^T Re
Rc = Rot.from_matrix(Rrel).mean()
print('const tool rotation (quat xyzw)', Rc.as_quat(), 'euler zyx deg', Rc.as_euler('zyx', degrees=True))
dev = (Rot.from_matrix(Rrel) * Rc.inv()).magnitude()
print('orientation residual deg: mean', np.degrees(dev).mean(), 'max', np.degrees(dev).max())
```