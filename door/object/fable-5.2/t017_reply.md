HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, catches only its end, and slides off before the latch releases.

Run 16 shows the hand-placement response is spread over several inputs. For a shift along the lever in the approach and turn phases, handle_to_eef_pos alone reproduces about 0.36-0.42 of the reference response, handle_pos about 0.15 and door_to_eef_pos about 0.1. door_pos alone gives about 0.4, though that input has a tiny sigma and probably acts as a proxy for door yaw, so my "whole door moved" reference is not a clean one. For vertical shifts handle_to_eef_pos plus handle_pos gives 0.86. So I cannot assume that shifting the handle inputs by 45 mm moves the hand by 45 mm; I need a closed-loop measure of where the policy drives the hand. For that I need the arm's kinematics, so that I can (a) convert joint actions into commanded Cartesian hand motion and (b) build consistent counterfactual observations with the hand displaced along the lever. I will implement the Panda forward kinematics from remembered DH parameters and validate it against the recorded eef_pos and eef_quat (the residual should be a constant base offset with sub-millimetre scatter). If that fails I will fall back to a data-fitted local Jacobian.

```python
# Panda forward kinematics from REMEMBERED modified-DH parameters (assumption, validated against data below)
DH_A = np.array([0, 0, 0, 0.0825, -0.0825, 0, 0.088])
DH_D = np.array([0.333, 0, 0.316, 0, 0.384, 0, 0])
DH_AL = np.array([0, -np.pi/2, np.pi/2, np.pi/2, -np.pi/2, np.pi/2, np.pi/2])
TOOL_Z = 0.107 + 0.097     # flange + grip-site offset (remembered robosuite values)

def fk(qs):
    # qs [N,7] -> grip-site position [N,3] and link-7 rotation [N,3,3] in robot base frame
    N_ = qs.shape[0]
    T = np.tile(np.eye(4), (N_, 1, 1))
    for j in range(7):
        ct, st = np.cos(qs[:, j]), np.sin(qs[:, j]); ca, sa = np.cos(DH_AL[j]), np.sin(DH_AL[j])
        A = np.zeros((N_, 4, 4))
        A[:, 0, 0] = ct; A[:, 0, 1] = -st; A[:, 0, 3] = DH_A[j]
        A[:, 1, 0] = st * ca; A[:, 1, 1] = ct * ca; A[:, 1, 2] = -sa; A[:, 1, 3] = -sa * DH_D[j]
        A[:, 2, 0] = st * sa; A[:, 2, 1] = ct * sa; A[:, 2, 2] = ca; A[:, 2, 3] = ca * DH_D[j]
        A[:, 3, 3] = 1
        T = T @ A
    p = T[:, :3, 3] + TOOL_Z * T[:, :3, 2]
    return p, T[:, :3, :3]

O_all = TR['obs'].reshape(-1, 64)
p_fk, R7 = fk(O_all[:, 14:21])
res = O_all[:, 49:52] - p_fk
print('eef_pos - FK: mean', res.mean(0), 'std', res.std(0), 'max abs dev from mean', np.abs(res - res.mean(0)).max(0))
BASE = res.mean(0)
# orientation: eef_quat frame vs link-7 frame: R7^T * R_eef should be a constant rotation
Re_all = quat_to_R_batch(O_all[:, 52:56])
Rrel = np.einsum('nji,njk->nik', R7, Re_all)
print('R7^T R_eef mean:\n', Rrel.mean(0), '\n std max', Rrel.std(0).max())
# same check on target data
O_tg = TG['obs'].reshape(-1, 64)
p2, _ = fk(O_tg[:, 14:21]); res2 = O_tg[:, 49:52] - p2
print('target: eef_pos - FK mean', res2.mean(0), 'std', res2.std(0))
```