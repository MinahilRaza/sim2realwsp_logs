HYPOTHESIS: The target environment adds delta(t) = constant world-frame offset b ≈ (+0.015, +0.015, 0) m plus white noise (3 mm/axis) to the observed carton position; the policy is steered mainly by milk_to_eef_pos, where the offset appears as R(t)^T·b (a function of hand orientation), so the hand is positioned ~2 cm off the real carton and the grasp fails or is delayed.

The orientation-dependent offset can be approximated well by a function that is affine in eef_quat: a constant correction leaves 8 mm mean (20 mm at the 95th percentile) residual near the carton, the analytic first-order expansion of R(q)^T·b around the mean hand orientation leaves 1.4 mm mean (6.8 mm p95), and using the identity |q|²=1 to cancel the dominant second-order term brings this to 0.9 mm mean (3.5 mm p95, 4.5 mm max) before the grasp and 0.5 mm mean while holding — below the 3 mm sensor noise. This can be written into the first layer exactly: the milk_pos offset is a pure bias shift of b0, and the milk_to_eef_pos offset becomes a bias shift plus a change of the eef_quat columns of W0 routed through the milk_to_eef_pos columns. Now I will build these candidates in memory (no saving yet) and run the offline check at the action level: the edited policy on offset-corrupted training states should reproduce the original policy on the clean states, and on recorded target states it should reproduce the original policy fed exactly de-biased observations. For contrast I will include a fundamentally different downstream fix: cancelling the mean effect of the offset at the output bias b2.

```python
mu, sd = NORM['obs_mean'].astype(np.float64), np.sqrt(NORM['obs_var'].astype(np.float64) + float(NORM['epsilon']))
W_orig = {n: load_original(n).astype(np.float64) for n in NAMES}

def build_input_fix(b, mode, q0=None, lam=None, const=None):
    """first-layer recalibration: make W0 x + b0 see (milk_pos - b) and (m2e - approx(R^T b))"""
    Wn = {n: W_orig[n].copy() for n in NAMES}
    W0 = W_orig['W0']
    Wn['b0'] = Wn['b0'] - W0[:, mp] @ (b / sd[mp])                       # milk_pos: exact, world-frame constant
    if mode == 'milk_only': return Wn
    if mode == 'const':
        c, G = const, np.zeros((3, 4))
    else:
        global Mq
        Mq_b = quad_forms(b)
        G = np.zeros((3, 4)); c = np.zeros(3)
        for k in range(3):
            Mk = Mq_b[k] + (0 if lam is None else lam[k]) * np.eye(4)
            G[k] = 2 * q0 @ Mk; c[k] = -(q0 @ Mk @ q0) - (0 if lam is None else lam[k])
    A = W0[:, me] / sd[me]                                               # (256,3): effect of metres of m2e on pre0
    Wn['b0'] = Wn['b0'] - A @ (c + G @ mu[eq])
    Wn['W0'][:, eq] = Wn['W0'][:, eq] - A @ G * sd[eq]
    return Wn

const_c = exact[flat(near) | flat(grasped)].mean(0)
cands = {'(b) b0 only, constant m2e offset': build_input_fix(b_w, 'const', const=const_c),
         '(c) b0 + W0[eef_quat], taylor': build_input_fix(b_w, 'taylor', q0=q0),
         '(d) b0 + W0[eef_quat], taylor+unit-norm': build_input_fix(b_w, 'taylor', q0=q0, lam=lam)}

# downstream alternative: cancel the mean action shift caused by the offset at b2 (mean over pre-grasp + grasped states)
Oc = corrupt(OT)                                  # offset only, on clean training states
a_clean = policy_act(W_orig, OT.reshape(-1, 64))
*_, out_c = policy_forward(W_orig, Oc.reshape(-1, 64)); *_, out_0 = policy_forward(W_orig, OT.reshape(-1, 64))
msk = flat(pre) | flat(grasped)
Wb2 = {n: W_orig[n].copy() for n in NAMES}; Wb2['b2'] = Wb2['b2'] - (out_c - out_0)[msk].mean(0)
cands['(f) output bias b2 shift (mean effect)'] = Wb2
cands['(a) original, no fix'] = W_orig

def report(Wn, Ocorr, a_ref, masks):
    a = policy_act(Wn, Ocorr.reshape(-1, 64)); da = a - a_ref
    return {k: (np.sqrt((da[m][:, :7]**2).mean()), np.abs(da[m][:, :7]).max(), np.sqrt((da[m][:, 7]**2).mean()), (np.sign(a[m][:, 7]) != np.sign(a_ref[m][:, 7])).mean()) for k, m in masks.items()}

print('CHECK 1: offset-corrupted TRAINING states; reference = original policy on clean states')
print('         entries: rms joint-action error / max joint-action error / rms gripper error / fraction gripper sign flips')
for nm, Wn in cands.items():
    r = report(Wn, Oc, a_clean, sets)
    print(f'{nm:42s} ' + ' | '.join(f'{k}: {v[0]:.3f}/{v[1]:.2f}/{v[2]:.3f}/{v[3]:.4f}' for k, v in r.items()))

# CHECK 2: recorded TARGET states; reference = original policy on exactly de-biased observations
OG = tg['obs'].astype(np.float64)
OG_deb = OG.copy(); OG_deb[:, :, mp] -= b_w; OG_deb[:, :, me] -= bg_tg
a_ref_tg = policy_act(W_orig, OG_deb.reshape(-1, 64))
phg = tg['phases']; fg = tg['phase_first_step'][:, 1]
pre_g = np.zeros((20, T), bool)
for j in range(20): pre_g[j, :(fg[j] if fg[j] >= 0 else T)] = True
near_g = pre_g & (np.linalg.norm(OG_deb[:, :, me], axis=2) < 0.12)
sets_g = {'all': np.ones(20*T, bool), 'pre-grasp': flat(pre_g), 'near pre-grasp': flat(near_g), 'grasped': flat(phg[:, :, 1])}
print('\nCHECK 2: recorded TARGET states; reference = original policy on exactly de-biased observations')
for nm, Wn in cands.items():
    r = report(Wn, OG, a_ref_tg, sets_g)
    print(f'{nm:42s} ' + ' | '.join(f'{k}: {v[0]:.3f}/{v[1]:.2f}/{v[2]:.3f}/{v[3]:.4f}' for k, v in r.items()))
```