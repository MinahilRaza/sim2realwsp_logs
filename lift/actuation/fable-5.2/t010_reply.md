HYPOTHESIS: The 2-step action delay (with the softer, about kp 25, controller) turns the policy's lateral and wrist position loops (joints 0, 2, 4, 5, 6) into a slow limit cycle with a period of about 10 to 14 steps; the gripper command rides on that oscillation and crosses zero early, so the fingers close 1 to 2 cm too high and the cube is pinched near its top, slips, or hangs below the success height.

The data models are good enough to build on. The velocity response fits at R2 above 0.98 in both environments (training d_a 0.087, d_v 0.44; target d_a 0.047, d_v 0.56, close to my remembered kp 50 and kp 25 values), a constant kinematic map from joint motion to end-effector position and orientation fits at R2 0.97 to 0.99, and before the grasp the gripper-to-cube vector changes exactly opposite to the end-effector position. Extrapolating joint position two steps ahead with velocity alone explains 0.59 to 0.98 of the two-step displacement in the target (worst on the oscillating joint 2), and adding the acceleration observation raises that to 0.88 to 0.98 with a coefficient near 0.005, which is the constant-acceleration kinematic value. Before designing the edit I want a way to predict closed-loop behaviour that I can validate against what was recorded. I will linearise the loop at recorded descent states: the policy's local gain from finite-difference forward passes, the observation map from the kinematic fit, and the fitted joint response with the appropriate delay, then look at the dominant closed-loop eigenvalue. This is a fitted response model used for analysis, not a simulator. If it predicts a growing mode with a period near 10 steps for the target and none of that kind for training, it reproduces the diagnosis and I can use it to compare candidate fixes.

```python
import numpy as np

# ---- fitted joint response per environment (single tap) ----
def plant_fit(o, a, d):
    P = np.zeros((7, 4))
    for j in range(7):
        X, Y = stack_reg(o, a, lambda oe, ae: (np.stack([ae[2 - d:499 - d, j], oe[2:499, 31 + j]], 1), np.stack([oe[3:500, 10 + j] - oe[2:499, 10 + j], oe[3:500, 31 + j]], 1)))
        c, r2 = lsq(X, Y)
        P[j] = [c[0, 0], c[1, 0], c[0, 1], c[1, 1]]   # c_a, c_v, d_a, d_v
    return P
P_tr, P_tg = plant_fit(otr, atr, 0), plant_fit(otg, atg, 2)
print('plant train  (c_a,c_v,d_a,d_v) mean over joints:', P_tr.mean(0).round(4))
print('plant target (c_a,c_v,d_a,d_v) mean over joints:', P_tg.mean(0).round(4))
# acc observation model: acc_t ~ e_u*u_{t-1} + e1*v_t + e2*v_{t-1}
def acc_fit(o, a, d):
    E = np.zeros((7, 3))
    for j in range(7):
        X, Y = stack_reg(o, a, lambda oe, ae: (np.stack([ae[2 - d:499 - d, j], oe[3:500, 31 + j], oe[2:499, 31 + j]], 1), oe[3:500, 38 + j]))
        c, r2 = lsq(X, Y); E[j] = c
    return E
E_tr, E_tg = acc_fit(otr, atr, 0), acc_fit(otg, atg, 2)
print('acc model train  (e_u,e1,e2) mean:', E_tr.mean(0).round(3), ' target:', E_tg.mean(0).round(3))

# ---- kinematic map near the table (eef z < 0.93), pooled ----
oall = np.concatenate([otr, otg])
dq_ = (oall[:, 1:, 10:17] - oall[:, :-1, 10:17]).reshape(-1, 7)
dk_ = np.concatenate([oall[:, 1:, 45:48] - oall[:, :-1, 45:48], oall[:, 1:, 48:52] - oall[:, :-1, 48:52], oall[:, 1:, 52:56] - oall[:, :-1, 52:56]], 2).reshape(-1, 11)
m_ = (oall[:, :-1, 47] < 0.93).reshape(-1)
Jk, r2k = lsq(dq_[m_], dk_[m_])
Jk = Jk.T      # [11, 7]: rows eef_pos(3), eef_quat(4), eef_quat_site(4)
print('kinematic fit near table R2:', r2k.round(3))

def obs_jac_q(obs, grasped=False):
    # d obs / d q  [60,7] at a given observation (pre-grasp: cube static, g2c = cube - eef)
    G = np.zeros((60, 7)); q = obs[10:17]
    G[10:17] = np.eye(7); G[17:24] = np.diag(-np.sin(q)); G[24:31] = np.diag(np.cos(q))
    G[45:48] = Jk[:3]; G[48:52] = Jk[3:7]; G[52:56] = Jk[7:11]
    if grasped: G[0:3] = Jk[:3]
    else: G[7:10] = -Jk[:3]
    return G

def policy_gain(Wd, obs, h=None):
    # finite-difference d action / d obs  [8,60], with clip (rows of saturated outputs -> 0)
    if h is None: h = 0.02 * np.sqrt(NORM['obs_var'] + NORM['epsilon'])
    Xp = obs[None] + np.diag(h); Xm = obs[None] - np.diag(h)
    Ap, Am = policy_forward(Wd, Xp)[5], policy_forward(Wd, Xm)[5]
    K = ((Ap - Am) / (2 * h[:, None])).T
    pre = policy_forward(Wd, obs[None])[5][0]
    K[np.abs(pre) > 1] = 0
    return K

def closed_loop(K, obs, P, E, d, grasped=False):
    G = obs_jac_q(obs, grasped)
    Kq = K[:7] @ G; Kv = K[:7, 31:38]; Kacc = K[:7, 38:45]
    ca, cv, da, dv = [np.diag(P[:, i]) for i in range(4)]
    eu, e1, e2 = [np.diag(E[:, i]) for i in range(3)]
    I, Z = np.eye(7), np.zeros((7, 7))
    # state: q, v, vprev, uprev(applied last step), a_{t-1}, ..., a_{t-d}
    n = 7 * (4 + d)
    A = np.zeros((n, n)); s = lambda i: slice(7 * i, 7 * i + 7)
    # policy output at time t as linear function of state: a_t = Kq q + Kv v + Kacc(eu*uprev + e1 v + e2 vprev)
    Arow = np.zeros((7, n)); Arow[:, s(0)] = Kq; Arow[:, s(1)] = Kv + Kacc @ e1; Arow[:, s(2)] = Kacc @ e2; Arow[:, s(3)] = Kacc @ eu
    if d == 0: Urow = Arow
    else:
        Urow = np.zeros((7, n)); Urow[:, s(3 + d)] = I
    A[s(0)] = 0; A[s(0), s(0)] = I; A[s(0), s(1)] = cv; A[s(0)] += ca @ Urow
    A[s(1), s(1)] = dv; A[s(1)] += da @ Urow
    A[s(2), s(1)] = I
    A[s(3)] = Urow
    if d >= 1:
        A[s(4)] = Arow
        for i in range(1, d): A[s(4 + i), s(3 + i)] = I
    ev = np.linalg.eigvals(A)
    k = np.argmax(np.abs(ev)); lam = ev[k]
    ang = abs(np.angle(lam))
    return abs(lam), (2 * np.pi / ang if ang > 1e-6 else np.inf), ev

def loop_summary(Wd, o, a, eps, P, E, d, offsets=(-30, -24, -18, -12, -6), label=''):
    rho, per = [], []
    for e in eps:
        tt = first_sustained_close(a, e)
        if tt is None or tt < 60: continue
        for off in offsets:
            ob = o[e, tt + off]
            r, p, _ = closed_loop(policy_gain(Wd, ob), ob, P, E, d)
            rho.append(r); per.append(p)
    rho, per = np.array(rho), np.array(per)
    print('%-44s n=%3d  spectral radius median %.3f (10%%..90%%: %.3f..%.3f)  frac>1: %.2f  median period of dominant mode %.1f steps' % (
        label, len(rho), np.median(rho), np.percentile(rho, 10), np.percentile(rho, 90), (rho > 1).mean(), np.median(per[np.isfinite(per)]) if np.isfinite(per).any() else np.inf))
    return rho, per

print('\nLinearised closed loop at recorded descent states (original policy):')
_ = loop_summary(W, otr, atr, range(20), P_tr, E_tr, 0, label='train states, train plant (kp50, delay 0)')
_ = loop_summary(W, otr, atr, range(20), P_tg, E_tg, 2, label='train states, target plant (kp25, delay 2)')
_ = loop_summary(W, otg, atg, range(20), P_tg, E_tg, 2, label='target states, target plant (kp25, delay 2)')
_ = loop_summary(W, otg, atg, range(20), P_tr, E_tr, 0, label='target states, train plant (kp50, delay 0)')
# separate the two changes
_ = loop_summary(W, otr, atr, range(20), P_tr, E_tr, 2, label='train states, kp50 + delay 2')
_ = loop_summary(W, otr, atr, range(20), P_tg, E_tg, 0, label='train states, kp25 + delay 0')
_ = loop_summary(W, otr, atr, range(20), P_tg, E_tg, 1, label='train states, kp25 + delay 1')
_ = loop_summary(W, otr, atr, range(20), P_tg, E_tg, 3, label='train states, kp25 + delay 3')
```