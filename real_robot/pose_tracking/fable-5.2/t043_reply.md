HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback has a loop gain well above 1 once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The preferred candidate survives the stress tests in the robot-side loop: 99 of 100 with no oscillation under every timing, noise, play and gate-off condition, 99 of 100 with shuffled start poses (the original manages 10), and all 20 recorded initial states of the target rollouts settle in both arm variants, with goal 0 at 0.024-0.039 m and goals 1-3 at 0.008-0.021 m. The single failing goal each time is the one at (-0.18, 0.29, 1.27), which also fails in training. One stress case fails badly: with the gripper joint observed open by 0.3 rad, success drops to 17 of 100 through hold distance. The gripper was closed in all recordings (-0.012 rad) and I have not checked whether the original policy has the same weakness, so I will check that now instead of assuming it. Before saving, I state the offline checks the edit should pass: (1) on recorded target observations of goals 1-3 during oscillation, with the action history regenerated from the edited policy's own outputs, the arm action swings should fall by at least a factor of 3 on a2-a5; (2) the per-frame velocity gains should lose their differencing while the position loop stays a contraction at the new hold points; (3) the static hold error for the four target goals should be below 0.04 m.

```python
def replay_own_history(Wd, obs_seq):
    """Recorded arm state, but the action-history part of the observation is regenerated from this policy's own outputs."""
    n = len(obs_seq); ah = obs_seq[0, 150:240].astype(float).reshape(10, 9).copy(); out = np.zeros((n, 9))
    for i in range(n):
        x = obs_seq[i].astype(float).copy(); x[150:240] = ah.ravel()
        a = np.clip(fwd(Wd, x), -3, 3); out[i] = a; ah = np.vstack([ah[1:], a])
    return out

print('CHECK 1: recorded target observations (oscillating tail), std of arm actions a0..a5: original (recorded) vs edited policy')
ratios = []
for k in [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]:
    n = min(LT[k], 400); s0 = max(60, n - 150); seq = T['obs'][k, s0:n]
    a_o = T['actions'][k, s0:n, :6]; a_e = replay_own_history(WF2, seq)[:, :6]; a_e_open = fwd_batch(WF2, seq)[:, :6]
    ratios.append(a_o.std(0)/a_e.std(0))
    if k in (1, 2, 3): print(f'  rollout {k} g{int(T["goal_id"][k])}: original {a_o.std(0).round(3)} | edited, own history {a_e.std(0).round(3)} | edited, recorded history {a_e_open.std(0).round(3)}')
ratios = np.array(ratios); print('  reduction factor of action std (own history), median over 15 rollouts:', np.median(ratios, 0).round(1), ' min:', ratios.min(0).round(1))

print('\nCHECK 2: linearisation of the EDITED policy at its own hold points')
for k in [1, 2, 3, 0]:
    H = HOLD[k]; q, a, e, res = fixed_point(WF2, H['tgt'], H['q'], H['a'], f1x=H['f1x'])
    x0 = static_obs(q, H['tgt'], a, H['f1x']); Jp = jac(WF2, x0); _, Jk = fk(np.r_[q, H['f1x']]); Jk = Jk[:, :6]; Jo = FP[k]['J']
    Kq = sum(Jp[:, fidx(h, 'q')[:6]] for h in range(6)); Ke = sum(Jp[:, fidx(h, 'err')] for h in range(6)); A = sum(Jp[:, 150+9*l:159+9*l] for l in range(10))
    L0 = HALF[:, None]*np.linalg.solve(np.eye(9) - A, Kq - 5*Ke @ Jk)[:6]
    vel_idx = [np.r_[fidx(h, 'qd')[:6], fidx(h, 'tv')] for h in range(6)]
    g_new = np.array([HALF[:, None]*Jp[:6, vi] for vi in vel_idx]); g_old = np.array([HALF[:, None]*Jo[:6, vi] for vi in vel_idx])
    print(f'  goal k={k}: hold error {np.linalg.norm(e):.3f} | position loop max |eig| {np.abs(np.linalg.eigvals(L0)).max():.2f} | action-history max |eig| {np.abs(np.linalg.eigvals(A)).max():.2f} | '
          f'velocity gains: mean sum-over-frames of |.| {np.abs(g_old).sum(0).mean():.3f} -> {np.abs(g_new).sum(0).mean():.3f}; mean |sum over frames| {np.abs(g_old.sum(0)).mean():.3f} -> {np.abs(g_new.sum(0)).mean():.3f}')

print('\nCHECK 3: static hold error (m) for the four target goals, edited:', [round(float(np.linalg.norm(fixed_point(WF2, HOLD[k]['tgt'], HOLD[k]['q'], HOLD[k]['a'], f1x=HOLD[k]['f1x'])[2])), 3) for k in range(4)])
print('gripper observed open by 0.3 rad, static hold error over 99 goals (p50): original %.3f, edited %.3f; closed: original %.3f, edited %.3f' % tuple(
    np.median(np.linalg.norm(fixed_point_batch(Wv, TGT, Q0, A0, f, iters=300)[2], axis=1)) for f in (np.full(len(TGT), -0.3), F1) for Wv in (Wn, WF2)))
```