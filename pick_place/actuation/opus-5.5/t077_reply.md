HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel "keep open while moving" cue and turns its gripper hover loop into a delayed relay oscillation that closes the fingers above the carton on the first attempt. The saved edit recalibrates the velocity reading (×1.4) and adds a 0.1 s finger-position predictor to compensate.

Neither hover-loop add-on beats best_1 robustly. A stronger finger-velocity brake gives at most 2–5 points of good closures, within probe noise. The −10 mm opening offset helps on the nominal plant (42 → 61 good) but hurts at delay 1 (16 never close) and half-way stiffness (36 offset). It also flips 2% of grasp-hold states to open, so it is a set-point patch and I reject it. best_1 stands. Its untested part is the carry. It changes arm actions in held-carry states by |Δa| ≈ 0.09, and a slower x convergence would cause ep-13-type releases outside the compartment. I will build a carry probe from each recorded target lift state. It uses the target-plant joint model, a local per-episode map from joint positions to hand and carton pose fitted on that episode's recorded carry segment (carton rigidly held), and the delayed action queue. It runs until the delayed release command arrives and records the carton x/y at release. First I validate that the original policy's probe releases match the recorded ones; then I compare best_1. If best_1's releases are no farther from the compartment, the carry phase is safe.

```python
CARRY_KEYS = list(range(7, 14)) + KIN
def carry_map(obs, e, t_lift, t_end, lam=1e-4):
    q = obs[e, t_lift:t_end, jp]; Q = np.c_[np.ones(len(q)), q, np.cos(q), np.sin(q)]
    qm = obs[e, t_lift-1:t_end-1, jp]; Qm = np.c_[np.ones(len(qm)), qm, np.cos(qm), np.sin(qm)]
    R = lam * np.eye(Q.shape[1]); R[0, 0] = 0
    Lc = np.linalg.solve(Q.T @ Q + R, Q.T @ obs[e, t_lift:t_end][:, CARRY_KEYS]); Ll = np.linalg.solve(Qm.T @ Qm + R, Qm.T @ obs[e, t_lift:t_end][:, LAG])
    res = np.abs(obs[e, t_lift:t_end][:, 7:9] - Q @ Lc[:, :2]).max()
    return Lc, Ll, res
def carry_probe(Wd, obs, act, e, t0, maps, JM, d, K=150):
    Lc, Ll = maps
    o = obs[e, t0].copy(); q = o[jp].copy(); vel = o[OBS_FIELDS['joint_vel']].copy(); qprev = obs[e, t0-1, jp].copy()
    queue = [act[e, t0-k] for k in range(d, 0, -1)]
    feat = lambda qq: np.r_[1, qq, np.cos(qq), np.sin(qq)]
    for k in range(K):
        a = policy_x(Wd, o); queue.append(a); aa = queue.pop(0)
        if aa[7] < 0: return t0 + k, o[7], o[8], o[9]
        vel_n = JM[:, 0, 0]*vel + JM[:, 0, 1]*aa[:7]; acc_n = JM[:, 1, 0]*vel + JM[:, 1, 1]*aa[:7]; q_n = q + JM[:, 2, 0]*vel + JM[:, 2, 1]*aa[:7]
        qprev, q, vel = q, q_n, vel_n
        o = o.copy(); o[jp] = q; o[OBS_FIELDS['joint_pos_cos']] = np.cos(q); o[OBS_FIELDS['joint_pos_sin']] = np.sin(q)
        o[OBS_FIELDS['joint_vel']] = vel; o[OBS_FIELDS['joint_acc']] = acc_n
        o[CARRY_KEYS] = feat(q) @ Lc; o[LAG] = feat(qprev) @ Ll
    return -1, o[7], o[8], o[9]
def carry_eval(Wd, obs, act, ph, eps, JM, d):
    out = []
    for e in eps:
        lf = np.where(ph[e, :, 2])[0]
        if len(lf) == 0: continue
        t_l = lf[0]; gs = ph[e, :, 1]
        off = np.where(~gs[t_l:])[0]; t_rel = t_l + (off[0] if len(off) else 499 - t_l)
        if t_rel - t_l < 10: continue
        Lc, Ll, res = carry_map(obs, e, t_l, min(t_rel + 3, 500))
        r_ = carry_probe(Wd, obs, act, e, t_l + 1, (Lc, Ll), JM, d)
        out.append([e, t_rel, obs[e, t_rel, 7], obs[e, t_rel, 8], r_[0], r_[1], r_[2], res])
    return np.array(out)
ce_o = carry_eval(W, obs_tg, act_tg, ph_tg, range(20), JM_tg, 2)
ce_b = carry_eval(QP_final, obs_tg, act_tg, ph_tg, range(20), JM_tg, 2)
print('cols: ep, rec release step, rec x, rec y | probe release step, x, y | map max resid (m)')
print('orig  :\n', np.round(ce_o, 3)); print('best_1:\n', np.round(ce_b[:, 4:7], 3))
in_x = lambda x: (x >= -0.095) & (x <= 0.10)
print('probe release x in compartment range: orig %d/%d, best_1 %d/%d; recorded %d/%d' % (in_x(ce_o[:, 5]).sum(), len(ce_o), in_x(ce_b[:, 5]).sum(), len(ce_b), in_x(ce_o[:, 2]).sum(), len(ce_o)))
```