HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in x plus 3 mm white noise per axis; the bias enters the first layer through the cube_pos-x and gripper_to_cube-x columns and shifts the policy's grasp about 1 cm off-centre, putting a fifth of grasps on the pad edge where they slip, while the noise causes only a zero-mean command spread that the arm averages out.

All three checks passed for the b0 candidate. On the 10,000 recorded target observations the edited policy matches the original applied to de-biased observations to 4e-8, so the cancellation is exact. On training observations corrupted with bias and noise, the largest mean action shift falls from 0.05–0.09 to 0.001–0.003 in every phase, and the remaining spread (0.06–0.09) is the noise alone. The sweep's response curve moved by exactly 10 mm. Now I will compare this against fundamentally different fixes on the same metrics: a constant output correction in b2 (subtracting the average action shift), a hidden-layer correction in b1 (linearised), and a noise-attenuation variant that halves the cube-reading columns about their operating mean. For each I will report the error against the intended action under target-like corruption and the change it causes on clean training observations. I also want to understand the grasp offset better before deciding whether exact cancellation is enough: whether the cube drifts toward the pad edge while held, and what the offset correlates with. I expect the output and hidden-layer corrections to leave a large state-dependent residual and the attenuation variant to distort clean behaviour.

```python
W = {n: load_original(n) for n in NAMES}
WA = make_b0_fix(0.010)
rng = np.random.default_rng(2)
Ot = tr['obs'].reshape(-1, 60); A0 = policy_act(W, Ot)
Oc = [corrupt(Ot, 0.010, 0.003, rng) for _ in range(4)]
Ob = corrupt(Ot, 0.010, 0.0, rng)

# --- alternative B: constant output correction (b2) ---
shiftB = (policy_act(W, Ob) - A0).mean(0)
WB = {k: v.copy() for k, v in W.items()}; WB['b2'] = W['b2'] - shiftB.astype(W['b2'].dtype)

# --- alternative C: hidden-layer correction (b1), linearised around mean first-layer change ---
_, _, h0_clean, _, _, _ = policy_forward(W, Ot); _, _, h0_bias, _, _, _ = policy_forward(W, Ob)
dh0 = (h0_bias - h0_clean).mean(0)
WC = {k: v.copy() for k, v in W.items()}; WC['b1'] = (W['b1'] - W['W1'] @ dh0).astype(W['b1'].dtype)

# --- alternative E: edit A + halve the six cube-reading columns about the normalisation mean (noise attenuation) ---
WE = {k: v.copy() for k, v in WA.items()}
WE['W0'][:, [0, 1, 2, 7, 8, 9]] *= 0.5

cands = {'original': W, 'A: b0 input-pathway shift': WA, 'B: b2 constant output shift': WB, 'C: b1 linearised shift': WC, 'E: A + halved cube columns': WE}
print('error vs intended (clean original) action; mean over 8 actions of [ |mean shift| , rms ] per phase')
print('%-30s | %-28s | %-28s | %-28s | clean-train rms change' % ('candidate', 'reach', 'near', 'lifted'))
for name, Wc in cands.items():
    Ac = np.stack([policy_act(Wc, o) for o in Oc]); Aclean = policy_act(Wc, Ot)
    row = []
    for ph, m in phases.items():
        row.append('%.3f , %.3f' % (np.abs((Ac - A0)[:, m].mean((0, 1))).mean(), np.sqrt(((Ac - A0)[:, m] ** 2).mean((0, 1))).mean()))
    print('%-30s | %-28s | %-28s | %-28s | %.3f' % (name, *row, np.sqrt(((Aclean - A0) ** 2).mean())))

# bias-only residual (no noise) to isolate how well each cancels the systematic part
print('\nbias-only residual rms vs intended action (no noise), all phases pooled:')
for name, Wc in cands.items():
    print('  %-30s %.4f' % (name, np.sqrt(((policy_act(Wc, Ob) - A0) ** 2).mean())))

# --- grasp offset: drift while held, and what it correlates with (training, 100 episodes) ---
o = tr['obs']; L = tr['is_success'].astype(bool)
rows = []
for i in range(100):
    if L[i].sum() < 60: continue
    idx = np.flatnonzero(L[i]); fl = idx[0]
    gx = o[i, :, 7]; gap = o[i, :, 56] - o[i, :, 57]
    early = gx[fl:fl + 15].mean(); late = gx[idx[-15:]].mean() if L[i, -1] else np.nan
    q = o[i, 0, 3:7]; yaw = np.degrees(2 * np.arctan2(q[2], q[3])) % 90
    rows.append(dict(ep=i, gx_early=early, gx_late=late, drift=late - early, cube_x0=o[i, 5, 0], cube_y0=o[i, 5, 1],
                     half=o[i, 5, 2] - 0.80, yaw_mod90=yaw, succ=int(tr['success'][i])))
D = pd.DataFrame(rows)
print('\nheld-phase drift of g2c_x (last 15 held steps - first 15), training episodes still holding at the end: n=%d' % D.drift.notna().sum())
for lo, hi in [(-0.03, -0.015), (-0.015, -0.005), (-0.005, 0.005), (0.005, 0.02)]:
    m = (D.gx_early > lo) & (D.gx_early <= hi) & D.drift.notna()
    print('  gx_early in (%.3f, %.3f]: n=%2d  mean drift %+.4f  sd %.4f' % (lo, hi, m.sum(), D.drift[m].mean(), D.drift[m].std()))
print('correlations of gx_early with: cube_x0 %.2f, cube_y0 %.2f, cube half-size %.2f, yaw mod 90 %.2f, |yaw-45| %.2f' % (
    D.gx_early.corr(D.cube_x0), D.gx_early.corr(D.cube_y0), D.gx_early.corr(D.half), D.gx_early.corr(D.yaw_mod90), D.gx_early.corr((D.yaw_mod90 - 45).abs())))
print('gripper pointing: mean eef_quat while lifted (train)', o[L][:, 48:52].mean(0).round(3), ' sd', o[L][:, 48:52].std(0).round(3))
```