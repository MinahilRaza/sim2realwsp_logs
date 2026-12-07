HYPOTHESIS: The target environment's handle_pos sensor reads +1.0 cm too far along world x (constant in every episode and at every step) and adds white Gaussian noise of 3 mm std per axis; both errors pass unchanged into handle_to_eef_pos, shifting the first-layer pre-activations by a fixed vector, so the policy positions the gripper about 1 cm off and is blocked short of the handle in about a third of episodes.

Run 14 saved the edit and confirmed it. The x error has no dependence on the true handle position (slopes 0.0006, -0.0003, 0.0006, each within about one standard error of zero, over a handle x range of 15 cm), so it is a pure offset and not a scale error. Only b0 changed (largest change 0.237); the saved policy on the recorded target observations matches the original policy on bias-removed observations to 2.3e-6. What remains uncorrected is the 3 mm sensor noise, which no exact first-layer edit can remove, because the door's rotation is observable only through the noisy handle reading and the handle height depends on the sine of the handle angle. I want a firmer bound on how much that noise can move the gripper before I decide to leave it. I will take the actual noise-induced action perturbations in the recorded target episodes, pass them through the joint-velocity model fitted on training data and the data-estimated Jacobian, and compute the open-loop gripper drift over the approach; this ignores the policy's own feedback, so it is an upper bound. I will also report which noise axis matters most and the tail of the per-step action jitter.

```python
# (a) per-axis contribution of handle noise to action jitter on clean train states (fixed seed)
rng = np.random.default_rng(2)
for ax, nm in enumerate('xyz'):
    e = np.zeros((Otr_all.shape[0], 3), np.float32); e[:, ax] = rng.normal(0, 0.003, Otr_all.shape[0])
    On = Otr_all.copy(); On[:, 3:6] += e; On[:, 10:13] += e
    d_ = policy_act(W, On) - a_tr_orig
    print(f'noise on handle {nm} only: action rms total {np.sqrt((d_ ** 2).mean()):.4f}  J4 {np.sqrt((d_[:, 3] ** 2).mean()):.4f}  gripper {np.sqrt((d_[:, 7] ** 2).mean()):.4f}')
# (b) tail of per-step noise-induced action std (from run 9 Monte Carlo, 16 samples per state)
for j, nm in ((3, 'joint 4'), (7, 'gripper')):
    v_ = nstd[:, :, j].ravel(); print(f'{nm}: per-step noise std percentiles 50/90/99/max: {np.percentile(v_, 50):.3f} {np.percentile(v_, 90):.3f} {np.percentile(v_, 99):.3f} {v_.max():.3f}')
# gripper command sign flips caused by noise in recorded target data (bias removed in both)
g_nb = a_nb.reshape(20, 500, 8)[:, :, 7]; g_cl = a_int.reshape(20, 500, 8)[:, :, 7]
print('gripper command sign differs between noisy and noise-free reading (bias removed): %.4f of steps; where |clean cmd|>0.2: %.5f' % ((np.sign(g_nb) != np.sign(g_cl)).mean(), ((np.sign(g_nb) != np.sign(g_cl)) & (np.abs(g_cl) > 0.2)).mean()))

# (c) open-loop upper bound of gripper drift from the actual noise-induced action perturbations in target episodes
# joint-velocity model v[t+1] = [v[t], a[t], 1] @ Be (fitted on train early steps, run 7); position step ~ dt * mean velocity (checked below)
jpT = fld(O_tg, 'joint_pos').astype(np.float64); jvT = fld(O_tg, 'joint_vel').astype(np.float64)
dq_true = jpT[:, 1:] - jpT[:, :-1]; dq_est = 0.05 * 0.5 * (jvT[:, 1:] + jvT[:, :-1])
print('\nposition step ~ 0.05 * mean velocity: R2 = %.4f' % (1 - ((dq_true - dq_est) ** 2).sum() / ((dq_true - dq_true.mean()) ** 2).sum()))
Av, Gv = Be[:7], Be[7:14]                       # row-vector convention: v_next = v @ Av + a @ Gv
print('spectral radius of velocity model:', np.abs(np.linalg.eigvals(Av)).max().round(3), ' steady-state displacement per unit one-step action (rad), diag:', np.diag(0.05 * Gv @ np.linalg.inv(np.eye(7) - Av)).round(4))
da = (a_nb - a_int).reshape(20, 500, 8)[:, :, :7]            # noise-only action perturbation (bias removed), as the edited policy will experience
dq = (jp_tr[:, 41:61] - jp_tr[:, 40:60]).reshape(-1, 7); de = (ee_tr[:, 41:61] - ee_tr[:, 40:60]).reshape(-1, 3); Jm, *_ = np.linalg.lstsq(dq, de, rcond=None)
for T0, T1 in ((0, 20), (0, 40), (0, 60), (40, 80), (0, 80)):
    v = np.zeros((20, 7)); q = np.zeros((20, 7))
    for t in range(T0, T1):
        vn = v @ Av + da[:, t] @ Gv; q += 0.05 * 0.5 * (v + vn); v = vn
    drift = q @ Jm
    print(f'open-loop drift from noise over steps {T0}-{T1}: joint rms (rad) {np.sqrt((q ** 2).mean(0)).round(4)} ; gripper rms (mm) xyz {(1000 * np.sqrt((drift ** 2).mean(0))).round(2)}  norm rms {1000 * np.sqrt((drift ** 2).sum(1).mean()):.2f}')
```