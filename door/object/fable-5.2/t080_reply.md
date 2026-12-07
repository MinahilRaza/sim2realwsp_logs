HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The ramped variant V7 does what it should at the start: on the recorded first steps its actions match the original (rms difference 0.09 against 0.22 for V4) and the gripper command is unchanged (+0.97, -0.31, +0.52 at steps 0-2, where V4 gives +0.39, -0.92, -0.29). But the ramp has a cost: while the hand approaches, the virtual joint positions drift relative to the true ones by about 1.4 mm/step of hand motion, and the untouched velocity inputs then disagree with that by up to 0.085 rad/s on joint 4, which changes the original policy's actions by an rms of 0.2 in the early reach. The consistent treatment is to give the network the virtual arm's joint velocity as well: the drift rate is proportional to the hand's velocity along the door normal, which is a linear function of joint velocity through the arm Jacobian, so it can be written as a rank-1 correction on the joint_vel inputs using an average Jacobian over reach states. I will build that correction, then test V7 with and without it on self-consistent trajectories (true positions and true velocities reconstructed from each training trajectory): the edited policy on the true states should reproduce the recorded actions. I compare the action mismatch by phase for V4, V7 and V7 with the velocity term.

```python
KR = 0.045 / D_RAMP; D0 = D0_MM / 1e3
def true_traj(O_hab, Aq, ramp=True, iters=3):
    """O_hab: (T,64) one habitual (training) trajectory. Returns true obs trajectory under the virtual-shift edit (positions + joint velocities)."""
    dL4 = O_hab @ L4.T + c4
    delta = dL4.copy()
    q_h = O_hab[:, 14:21]
    for _ in range(iters if ramp else 1):
        q_t = q_h + delta @ Aq.T; p_t = fk_full(q_t)[0]
        if ramp:
            h2e_t = O_hab[:, 3:6] - p_t
            delta = dL4 + KR * np.outer(h2e_t @ nbar - D0, lbar)
    q_t = q_h + delta @ Aq.T; p_t, R_t = fk_full(q_t); p_h, R_h = fk_full(q_h)
    Ot = O_hab.copy(); Ot[:, 14:21] = q_t; Ot[:, 21:28] = np.cos(q_t); Ot[:, 28:35] = np.sin(q_t)
    Ot[:, 49:52] = p_t; Ot[:, 10:13] = O_hab[:, 3:6] - p_t; Ot[:, 7:10] = O_hab[:, 0:3] - p_t
    dR = np.einsum('nij,nkj->nik', R_t, R_h)
    Ot[:, 52:56] = R_to_quat_batch(np.einsum('nij,njk->nik', dR, quat_to_R_batch(O_hab[:, 52:56])), O_hab[:, 52:56])
    Ot[:, 56:60] = R_to_quat_batch(np.einsum('nij,njk->nik', dR, quat_to_R_batch(O_hab[:, 56:60])), O_hab[:, 56:60])
    dq_extra = delta @ Aq.T                                   # q_true - q_hab
    vel_extra = np.gradient(dq_extra, 0.05, axis=0)           # extra joint velocity of the true arm
    Ot[:, 35:42] = O_hab[:, 35:42] + vel_extra
    return Ot, delta
# average position Jacobian over reach/approach states (hand still in front of the lever, handle untouched)
reach_m = (dn_bar > 15) & (np.abs(q_tr_) < 0.02) & suc_tr[:, None]
ix_r = np.argwhere(reach_m)[::3]
Jr, _, _ = jac6(obs_trn[ix_r[:, 0], ix_r[:, 1], 14:21].astype(np.float64))
Jp_bar = Jr[:, :3, :].mean(0)                                 # (3,7)
qd_r = obs_trn[ix_r[:, 0], ix_r[:, 1], 35:42].astype(np.float64)
vn_true = np.einsum('k,nkj,nj->n', nbar, Jr[:, :3, :], qd_r); vn_bar = qd_r @ (Jp_bar.T @ nbar)
print("normal hand velocity from constant mean Jacobian vs exact: R2 = %.3f, slope %.3f (n=%d states); mean |v_n| %.4f m/s" % (np.corrcoef(vn_true, vn_bar)[0, 1] ** 2, np.polyfit(vn_true, vn_bar, 1)[0], len(vn_true), np.abs(vn_true).mean()))
# virtual joint velocity: qd_v = qd_true - A dDelta/dt,  dDelta/dt = KR * lbar * nbar.(d h2e/dt) = -KR * lbar * (nbar^T Jp qd)
K_v = KR * np.outer(A_v4 @ lbar, Jp_bar.T @ nbar)             # qd_v = (I + K_v) qd_true
print("K_v (7x7, rank 1) max |entry| %.3f" % np.abs(K_v).max())
def build_general(G, L, c, Kv=None):
    Mraw = G @ L; craw = G @ c
    if Kv is not None: Mraw = Mraw.copy(); Mraw[35:42, 35:42] += Kv
    Wd = {k: load_original(k).astype(np.float64) for k in NAMES}
    Wn = Wd['W0'] / sig[None, :]                               # weights acting on raw (obs - mu)
    Wd['W0'] = Wd['W0'] + (Wn @ Mraw) * sig[None, :]
    Wd['b0'] = Wd['b0'] + Wn @ (Mraw @ mu + craw)
    return Wd
W_chk = build_general(G_V4, L4, c4); print("build_general reproduces V4:", np.abs(W_chk['W0'] - W_V4['W0']).max(), np.abs(W_chk['b0'] - W_V4['b0']).max())
W_V7 = build_general(G_V4, L7, c7); W_V7v = build_general(G_V4, L7, c7, K_v)
# self-consistent test on full trajectories (40 successful episodes)
eps_t = np.where(suc_tr)[0][::2][:40]
acc = {k: [] for k in ['V4', 'V7', 'V7v']}; info = []
for i in eps_t:
    Oh = obs_trn[i].astype(np.float64); a_rec = act_trn[i]
    Ot4, d4_ = true_traj(Oh, A_v4, ramp=False); Ot7, d7_ = true_traj(Oh, A_v4, ramp=True)
    acc['V4'].append(policy_act(W_V4, Ot4) - policy_act(Worig, Oh)); acc['V7'].append(policy_act(W_V7, Ot7) - policy_act(Worig, Oh)); acc['V7v'].append(policy_act(W_V7v, Ot7) - policy_act(Worig, Oh))
    info.append((Oh[:, 13], Oh[:, 6], dn_bar[i]))
qI = np.array([x[0] for x in info]); hI = np.array([x[1] for x in info]); dI = np.array([x[2] for x in info]); tI = np.tile(np.arange(500), (len(eps_t), 1))
phs = {'t<5': tI < 5, 'reach t 5-20': (tI >= 5) & (tI < 20), 'approach t 20-35': (tI >= 20) & (tI < 35) & (np.abs(qI) < 0.02), 'crossing/sweep (d_n<40,|q|<0.1,t<90)': (dI < 40) & (np.abs(qI) < 0.1) & (tI < 90) & (hI < 0.02),
       'turn 0.1<q<1.13': (qI > 0.1) & (qI < 1.13) & (hI < 0.05), 'pull 0.05<h<0.3': (hI >= 0.05) & (hI < 0.3), 'hold h>0.3': hI >= 0.3}
print("self-consistent action mismatch (edited policy on true state vs original on habitual state): joint-action rms | gripper mean abs")
for k_, mk in phs.items():
    print(f"  {k_:38s} n={mk.sum():5d} | " + " | ".join(f"{nm_}: {np.sqrt((np.array(acc[nm_])[mk][:, :7] ** 2).mean()):.3f} / {np.abs(np.array(acc[nm_])[mk][:, 7]).mean():.3f}" for nm_ in ['V4', 'V7', 'V7v']))
```