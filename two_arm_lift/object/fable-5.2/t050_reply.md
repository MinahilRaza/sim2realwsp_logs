HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

Run 49 confirmed the pieces I need: `init_T` holds the 100 target-geometry start states, `free_rollout` is the contact-free predictor and `touchdown` the yardstick. One weakness of the run-40 test is that after the first arm reaches the handle, the predictor lets it pass through the pot, so the second arm is evaluated against fictional states, and the 150-step horizon counts slow descents as failures. I will now write a variant that freezes each arm at its touchdown posture (a reasonable stand-in for both a grasp and a stall) and runs 300 steps. I re-evaluate the original policy, B alone, and A+B at strengths 0.85, 1.0, 1.15 and 1.3 on the 100 target starts and the 100 training starts. The check: x1.0 should reproduce roughly the run-40 numbers, and if the strong-delay cases counted as "not down" do come down cleanly later, the window is wide on the strong side; if they hover indefinitely, deadlock is real and x1.0 must not be exceeded.

```python
def free_rollout_freeze(act_fn, obs0, n_steps, b, freeze=True):
    """free_rollout, but each arm is frozen at the posture where its lower fingertip first reaches bar-top height (stand-in for grasp or stall)"""
    pot19 = obs0[:, :19].copy(); st = {}; gs = {}; N = len(obs0)
    frozen = {0: np.zeros(N, bool), 1: np.zeros(N, bool)}
    for r in (0, 1):
        g = obs0[:, 65 + 50*r].astype(float).copy(); gv = obs0[:, 67 + 50*r].astype(float).copy()
        gs[r] = (np.zeros(N), g, gv)
        st[r] = (obs0[:, F[f'robot{r}_joint_pos']].astype(float).copy(), obs0[:, F[f'robot{r}_joint_vel']].astype(float).copy(), obs0[:, F[f'robot{r}_joint_acc']].astype(float).copy(),
                 np.stack([g, -g, gv, -gv], 1), obs0[:, F[f'robot{r}_eef_quat']].astype(float).copy())
    O, A = [], []
    for t in range(n_steps + 1):
        o = build_obs(pot19, st); a = np.clip(act_fn(o), -1, 1); O.append(o); A.append(a)
        for r in (0, 1):
            if freeze:
                loc, _ = tips_local(o, r, tip=TIP); frozen[r] |= (loc[..., 2].min(-1) <= b + 0.0005)
            q, v, ac, g4, qe = st[r]; d = 0.05 * a[:, 8*r:8*r+7]; c = RESP[r]
            s, g, gv = gs[r]; s = np.clip(s + GRIP['speed'] * np.sign(a[:, 8*r+7]), -1, 1); tgt = 0.02 * (1 - s)
            cp, cv = GRIP['coefs'][r][0], GRIP['coefs'][r][1]
            g2 = np.clip(cp[0] * g + cp[1] * gv + cp[2] * tgt + cp[3], 0.0, 0.0405); gv2 = cv[0] * g + cv[1] * gv + cv[2] * tgt + cv[3]
            gs[r] = (s, g2, gv2)
            fz = frozen[r][:, None]
            qn = np.where(fz, q, q + c[:, 0] * d + c[:, 1] * v); vn = np.where(fz, 0.0, c[:, 2] * v + c[:, 3] * d); an = np.where(fz, 0.0, c[:, 4] * v + c[:, 5] * d)
            st[r] = (qn, vn, an, np.stack([g2, -g2, gv2, -gv2], 1), qe)
    return np.stack(O, 1), np.stack(A, 1)

init_R = obs_tr[:, 0].astype(float)
def eval_cand(name, Wx, n_steps=300, freeze=True, show=True):
    fnx = lambda o: policy_act(Wx, o.astype(np.float32))
    res = {}
    for env, o_init, b in (('TARGET', init_T, 0.084), ('TRAIN', init_R, 0.07)):
        P, A_ = free_rollout_freeze(fnx, o_init, n_steps, b, freeze=freeze)
        tds = [touchdown(P, r, b) for r in (0, 1)]
        clean = [(td['t'] >= 0) & (td['sd'] > 0.004) for td in tds]
        tmed = [np.median(td['t'][td['t'] >= 0]) if (td['t'] >= 0).any() else np.nan for td in tds]
        t90 = [np.percentile(td['t'][td['t'] >= 0], 90) if (td['t'] >= 0).any() else np.nan for td in tds]
        nd = [np.mean(td['t'] < 0) for td in tds]
        zmax = [np.median(P[:, :, 56 + 50*r].max(1) - P[:, 0, 56 + 50*r]) * 1000 for r in (0, 1)]
        res[env] = dict(P=P, A=A_, td=tds, clean=clean)
        if show: print(f'  {name:26s} {env:6s} clean r0 {clean[0].mean():.2f} r1 {clean[1].mean():.2f} both {(clean[0] & clean[1]).mean():.2f} | t_touch med {tmed[0]:.0f}/{tmed[1]:.0f} p90 {t90[0]:.0f}/{t90[1]:.0f} | not down {nd[0]:.2f}/{nd[1]:.2f} | rise mm {zmax[0]:.0f}/{zmax[1]:.0f}')
    return res
print('no-freeze, 150 steps (should reproduce run 40 for x1.0: TARGET 0.86/0.79/0.65, TRAIN 0.71/0.92/0.66):')
_ = eval_cand('A+B x1.0 nofreeze', edit_shoulder_dir(W_B, d_n, mref_c2, gam0), n_steps=150, freeze=False)
print('freeze at touchdown, 300 steps:')
RES = {}
RES['orig'] = eval_cand('original', W_orig)
RES['B'] = eval_cand('B only', W_B)
for x_ in (0.85, 1.0, 1.15, 1.3):
    RES[f'AB{x_}'] = eval_cand(f'A+B x{x_}', edit_shoulder_dir(W_B, d_n, mref_c2, {r: x_ * gam0[r] for r in (0, 1)}))
RES['A1.0'] = eval_cand('A only x1.0', edit_shoulder_dir(W_orig, d_n, mref_c2, gam0))
```