HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

The kernel still holds many variables from earlier runs, but I do not trust my memory of what each one means, so I will build a fresh, self-contained kinematics check. I use the Franka Panda link geometry from memory (an assumption) and fit only the base position and tool offset to the recorded hand positions; a residual of a millimetre or two would confirm the remembered geometry is usable. With that I get a Jacobian at any state and can ask where an action moves the hand. I then compare original and edited policies on the open-hand, tipped-cube training steps and on the closed-hand frozen steps, measuring the cosine between commanded hand motion and the direction to the cube. Normal first approaches calibrate what "moving towards the cube" looks like. A cosine near the approach value under the edit confirms the tilt edit yields a re-approach; a low or negative one would refute it.

```python
import numpy as np
np.random.seed(0)
# --- Panda forward kinematics from remembered modified-DH parameters (ASSUMPTION, validated against data below)
DH_a     = [0, 0, 0, 0.0825, -0.0825, 0, 0.088]
DH_d     = [0.333, 0, 0.316, 0, 0.384, 0, 0]
DH_alpha = [0, -np.pi/2, np.pi/2, np.pi/2, -np.pi/2, np.pi/2, np.pi/2]
def fk_RT(q):
    # q: (N,7) -> rotation (N,3,3) and translation (N,3) of link 7 in robot base frame
    N = q.shape[0]
    T = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
    for i in range(7):
        ca, sa = np.cos(DH_alpha[i]), np.sin(DH_alpha[i]); ct, st = np.cos(q[:, i]), np.sin(q[:, i])
        Ti = np.zeros((N, 4, 4))
        Ti[:, 0, 0] = ct;      Ti[:, 0, 1] = -st;     Ti[:, 0, 3] = DH_a[i]
        Ti[:, 1, 0] = st*ca;   Ti[:, 1, 1] = ct*ca;   Ti[:, 1, 2] = -sa; Ti[:, 1, 3] = -sa*DH_d[i]
        Ti[:, 2, 0] = st*sa;   Ti[:, 2, 1] = ct*sa;   Ti[:, 2, 2] = ca;  Ti[:, 2, 3] = ca*DH_d[i]
        Ti[:, 3, 3] = 1
        T = T @ Ti
    return T[:, :3, :3], T[:, :3, 3]
Dtr = np.load('/data/train_rollouts.npz', allow_pickle=True); Dtg = np.load('/data/target_rollouts.npz', allow_pickle=True)
otr, otg = Dtr['obs'], Dtg['obs']
# fit base position and tool offset (linear model of the data): eef = base + t07(q) + R07(q) p_tool
sub = otr.reshape(-1, 60)[::7]
R, tt = fk_RT(sub[:, 10:17])
A = np.zeros((sub.shape[0]*3, 6)); y = (sub[:, 45:48] - tt).reshape(-1)
for k in range(3):
    A[k::3, k] = 1.0
    A[k::3, 3:6] = R[:, k, :]
sol, *_ = np.linalg.lstsq(A, y, rcond=None)
base, ptool = sol[:3], sol[3:]
def eef_of(q):
    R, tt = fk_RT(q); return base + tt + np.einsum('nij,j->ni', R, ptool)
for tag, o in [('train', otr), ('target', otg)]:
    oo = o.reshape(-1, 60)[3::11]
    r = eef_of(oo[:, 10:17]) - oo[:, 45:48]
    print(f'kinematics check {tag}: rms residual {1000*np.sqrt((r**2).sum(1).mean()):.2f} mm, max {1000*np.abs(r).max():.2f} mm')
print('fitted base', np.round(base, 4), 'tool offset in link-7 frame', np.round(ptool, 4))
def jac(q, eps=1e-5):
    J = np.zeros((q.shape[0], 3, 7))
    for i in range(7):
        dq = np.zeros(7); dq[i] = eps
        J[:, :, i] = (eef_of(q + dq) - eef_of(q - dq)) / (2*eps)
    return J
# sign convention of gripper_to_cube_pos
oo = otr.reshape(-1, 60)[::50]
print('g2c == cube - eef ? max err', np.abs(oo[:, 7:10] - (oo[:, 0:3] - oo[:, 45:48])).max(), '| g2c == eef - cube ? max err', np.abs(oo[:, 7:10] - (oo[:, 45:48] - oo[:, 0:3])).max())
orig = {n: load_original(n) for n in ['W0','b0','W1','b1','W2','b2']}; ed = current_weights()
def tilt_deg(o):
    return np.degrees(2*np.arcsin(np.clip(np.sqrt(o[..., 3]**2 + o[..., 4]**2), 0, 1)))
def report(name, o, to_cube_sign):
    a0 = policy_act(orig, o); a1 = policy_act(ed, o)
    J = jac(o[:, 10:17])
    v0 = np.einsum('nij,nj->ni', J, a0[:, :7]) * 2.5   # mm per step (2.5 mrad per unit action, from hold fit)
    v1 = np.einsum('nij,nj->ni', J, a1[:, :7]) * 2.5
    tc = to_cube_sign * o[:, 7:10]; dist = np.linalg.norm(tc, axis=1); u = tc / dist[:, None]
    c0 = (v0*u).sum(1); c1 = (v1*u).sum(1)   # commanded closing speed towards cube (mm/step)
    cos0 = c0 / (np.linalg.norm(v0, axis=1) + 1e-9); cos1 = c1 / (np.linalg.norm(v1, axis=1) + 1e-9)
    print(f'{name:46s} n={o.shape[0]:5d} dist {1000*np.median(dist):5.1f} mm | hand speed cmd orig {np.median(np.linalg.norm(v0,axis=1)):.2f} -> edit {np.median(np.linalg.norm(v1,axis=1)):.2f} mm/step'
          f' | closing speed {np.median(c0):+.2f} -> {np.median(c1):+.2f} | cos {np.median(cos0):+.2f} -> {np.median(cos1):+.2f} | vz {np.median(v0[:,2]):+.2f} -> {np.median(v1[:,2]):+.2f} | a7 {a0[:,7].mean():+.2f} -> {a1[:,7].mean():+.2f}')
sgn = 1.0 if np.abs(oo[:, 7:10] - (oo[:, 0:3] - oo[:, 45:48])).max() < 1e-3 else -1.0
for tag, o in [('train', otr), ('target', otg)]:
    E = o.shape[0]; t = np.broadcast_to(np.arange(500), (E, 500))
    opening = o[..., 56] - o[..., 57]; g2c = np.linalg.norm(o[..., 7:10], axis=-1); tl = tilt_deg(o); cz = o[..., 2] - 0.80
    m_app = (t >= 20) & (t < 70) & (opening > 0.07)
    report(f'{tag} normal approach t=20..70', o[m_app], sgn)
    m_open_tip = (opening > 0.07) & (g2c > 0.03) & (tl > 45)
    if m_open_tip.sum():
        eps_ = [(int(e), int(m_open_tip[e].sum())) for e in range(E) if m_open_tip[e].any()]
        print('   open hand, tipped cube: episodes (ep, n steps):', eps_)
        report(f'{tag} open hand far, cube tipped >45 deg', o[m_open_tip], sgn)
    m_cl_tip = (opening < 0.01) & (g2c > 0.03) & (tl > 45) & (cz < 0.04)
    if m_cl_tip.sum():
        eps_ = [(int(e), int(m_cl_tip[e].sum())) for e in range(E) if m_cl_tip[e].any()]
        print('   closed hand, tipped cube (frozen): episodes (ep, n steps):', eps_)
        report(f'{tag} closed hand far, cube tipped >45 deg', o[m_cl_tip], sgn)
    m_cl_up = (opening < 0.01) & (g2c > 0.03) & (tl < 5) & (cz < 0.04)
    if m_cl_up.sum():
        report(f'{tag} closed hand far, cube upright (<5 deg)', o[m_cl_up], sgn)
```