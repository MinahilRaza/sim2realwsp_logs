HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50, so unsaturated joint commands deliver 60% of their training force and the handle stalls near 1.09 rad for door rotations at one end of the range; the delay additionally makes the policy's rate-feedback loops oscillate with a 6-9 step period, which limits how much output gain can be added safely.

The remembered Panda kinematics are confirmed by the data: with a fitted base position of (-0.56, 0, 0.912) and a tool offset of 0.097 m along the flange axis, the forward kinematics reproduce the recorded end-effector position with 0.04 mm rms error (0.2 mm max), and both quaternion channels are fixed rotations of the flange frame (spread 0.0001). So I can compute exact derivatives of all pose observations with respect to the joints. I will now assemble the multi-joint linearised loop of the free arm: per-joint response constants for each environment, the action delay, the acceleration observation model, exact kinematics, and the policy's Jacobian at recorded states with saturated outputs contributing no feedback. For each sampled state I get the dominant closed-loop root and its period. The validation is the same as before (training stable, target lightly damped with a period near 7), and then I compare the candidate edits: output gain alone, output gain with a reduced velocity reading, and a position look-ahead.

```python
# ---- kinematic observation model (validated FK) ----
Rtool = {}
k0 = idx[0]
for nm, sl in (('eef_quat', slice(52, 56)), ('eef_quat_site', slice(56, 60))):
    qv = Oall[k0, sl]; Rtool[nm] = fk_flange(Oall[k0, 14:21])[:3, :3].T @ quat_xyzw_to_R(qv / np.linalg.norm(qv))
def R_to_quat_xyzw(R, ref):
    w = np.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2]); y = np.copysign(y, R[0, 2] - R[2, 0]); z = np.copysign(z, R[1, 0] - R[0, 1])
    qv = np.array([x, y, z, w])
    return qv if qv @ ref >= 0 else -qv
def obs_from_q(o_ref, q):
    o = o_ref.copy(); T = fk_flange(q)
    eef = base + T[:3, 3] + T[:3, :3] @ tool
    o[14:21] = q; o[21:28] = np.cos(q); o[28:35] = np.sin(q)
    o[49:52] = eef; o[7:10] = o_ref[0:3] - eef; o[10:13] = o_ref[3:6] - eef
    o[52:56] = R_to_quat_xyzw(T[:3, :3] @ Rtool['eef_quat'], o_ref[52:56]); o[56:60] = R_to_quat_xyzw(T[:3, :3] @ Rtool['eef_quat_site'], o_ref[56:60])
    return o
chk = np.array([np.abs(obs_from_q(Oall[k], Oall[k, 14:21]) - Oall[k]).max() for k in idx[:300]])
print('kinematic observation model: max abs reconstruction error over 300 states: %.5f' % chk.max())

def obs_jac_q(o_ref, eps=1e-5):
    q0 = o_ref[14:21]; G = np.zeros((64, 7))
    for j in range(7):
        dq = np.zeros(7); dq[j] = eps
        G[:, j] = (obs_from_q(o_ref, q0 + dq) - obs_from_q(o_ref, q0 - dq)) / (2 * eps)
    return G

def policy_gains(Wd, o_ref, eps=1e-4):
    # Jacobian of pre-clip arm actions wrt raw obs (8x64), then total derivative wrt q, v, acc
    base_a = policy_forward(Wd, o_ref[None])[-1][0]
    Jo = np.zeros((8, 64))
    Op = np.repeat(o_ref[None], 64, 0) + np.diag(eps * sig); Om = np.repeat(o_ref[None], 64, 0) - np.diag(eps * sig)
    Jo = ((policy_forward(Wd, Op)[-1] - policy_forward(Wd, Om)[-1]) / (2 * eps * sig[:, None])).T
    Kq = Jo @ obs_jac_q(o_ref); Kv = Jo[:, 35:42]; Ka = Jo[:, 42:49]
    return base_a, Kq[:7], Kv[:7], Ka[:7]

def closed_loop_root(Wd, o_ref, PL, delay):
    a0, Kq, Kv, Ka = policy_gains(Wd, o_ref)
    unsat = (np.abs(a0[:7]) < 1.0).astype(float)[:, None]
    Kq, Kv, Ka = Kq * unsat, Kv * unsat, Ka * unsat
    A, B, C, E, kp, kd = PL['A'], PL['B'], PL['C'], PL['E'], PL['kp'], PL['kd']
    nb = 4 + delay; n = 7 * nb; I = np.eye(7); Z = np.zeros((7, 7))
    def blk(i): 
        M = np.zeros((7, n)); M[:, 7 * i:7 * i + 7] = I; return M
    q_, v_, qp_, up_ = blk(0), blk(1), blk(2), blk(3)
    acc = kp * (0.05 * up_ - (q_ - qp_)) - kd * v_
    a = Kq @ q_ + Kv @ v_ + Ka @ acc
    u = a if delay == 0 else blk(4)
    rows = [q_ + C * v_ + E * u, A * v_ + B * u, q_, u]
    for i in range(delay):
        rows.append(blk(5 + i) if i < delay - 1 else a)
    F = np.concatenate(rows)
    ev = np.linalg.eigvals(F); k = np.argmax(np.abs(ev)); lam = ev[k]
    period = 2 * np.pi / abs(np.angle(lam)) if abs(np.angle(lam)) > 1e-6 else np.inf
    return abs(lam), period, unsat.sum()

# sampled states: free-space final approach (train rollouts) and turn phase
rng = np.random.default_rng(2)
def pick(D, n_ep, cond, m):
    O = D['obs'][:n_ep].reshape(-1, 64); mask = cond(D['obs'][:n_ep]).reshape(-1)
    S = O[mask]; return S[rng.choice(len(S), size=min(m, len(S)), replace=False)]
approach = lambda O: (np.linalg.norm(O[..., 10:13], axis=-1) > 0.02) & (np.linalg.norm(O[..., 10:13], axis=-1) < 0.10) & (np.abs(O[..., 13]) < 0.03)
turning = lambda O: (np.abs(O[..., 13]) > 0.3) & (np.abs(O[..., 13]) < 1.0) & (O[..., 6] < 0.1)
S_app_tr, S_turn_tr = pick(tr, 100, approach, 120), pick(tr, 100, turning, 120)
S_app_tg, S_turn_tg = pick(tg, 20, approach, 120), pick(tg, 20, turning, 120)

def summarize(Wd, S, PL, delay):
    R = np.array([closed_loop_root(Wd, o, PL, delay) for o in S])
    fin = R[:, 1][np.isfinite(R[:, 1])]
    return 'root median %.2f, 90th pct %.2f, frac>=1: %.2f, median period %.1f, unsat joints %.1f' % (np.median(R[:, 0]), np.percentile(R[:, 0], 90), (R[:, 0] >= 1).mean(), np.median(fin) if len(fin) else np.inf, R[:, 2].mean())
print('ORIGINAL policy')
print('  train plant, no delay, approach states (train):', summarize(W, S_app_tr, PL_TR, 0))
print('  train plant, no delay, turn states (train):    ', summarize(W, S_turn_tr, PL_TR, 0))
print('  target plant, delay 2, approach states (target):', summarize(W, S_app_tg, PL_TG, 2))
print('  target plant, delay 2, turn states (target):    ', summarize(W, S_turn_tg, PL_TG, 2))
print('  target plant, delay 0 (gain change only), turn states:', summarize(W, S_turn_tg, PL_TG, 0))
print('  train plant, delay 2 (delay only), turn states:      ', summarize(W, S_turn_tg, PL_TR, 2))
```