HYPOTHESIS: The target environment makes the arm about 0.71x as fast (the joint controller behaves like the training one slowed in time by 0.71) and delays every action by two control steps; the policy's decisions depend on the joint speed it reads, so the slower arm produces premature gripper closing and sustained finger oscillation during the approach, which knocks the carton over or gives a bad grasp in most failed episodes; the dead time adds small oscillations but is not the main cause.

The carry comparison shows the same path in both environments within a few centimetres (carton height 0.97-1.04 m, last contact at y of 0.08-0.15 in the target against 0.10-0.15 in training) and about 1.4 times more steps from lift to release, which is the slowed-time factor again; the carry itself needs no correction. I now want the comparison of fundamentally different fixes, with numbers for both environments, all as actual weight edits evaluated by forward passes: (A1) the joint-velocity reading rescale at 0.71, with 0.65 and 0.78 to show sensitivity; (A2) a bias on the gripper output that cancels the measured shift (a patch of the symptom); (A3) a first-layer anticipation edit that advances all arm-position inputs by two steps of joint velocity using averaged kinematic Jacobians; (A4) a larger output gain on the arm rows to "act more strongly". The measures are: agreement with training at corresponding start states, share of close commands in the target approach, open commands while holding, shift of the release command, mismatch to the two-steps-later reference, and how much each edit alters the behaviour on training states. I expect A1 to restore the training outputs across gripper and arm, A2 to fix only the gripper sign at the cost of earlier release, and A3 and A4 to leave the premature closing in place.

```python
# ---------- build candidate weight sets ----------
def make_bias(Wd, delta):
    Wn = {k: v.copy() for k, v in Wd.items()}; Wn['b2'][7] -= delta; return Wn
def make_armgain(Wd, g):
    Wn = {k: v.copy() for k, v in Wd.items()}; Wn['W2'][:7] *= g; Wn['b2'][:7] *= g; return Wn

# averaged kinematic Jacobians d(obs_i)/d(q_j) by finite differences through the kinematic model, over recorded target+train states
rs = np.random.RandomState(1)
samp = np.concatenate([obs_tg.reshape(-1, 64)[rs.choice(10000, 2500, replace=False)], obs_tr.reshape(-1, 64)[rs.choice(50000, 2500, replace=False)]])
pos_cols = list(range(0, 3)) + list(range(14, 35)) + list(range(49, 56))       # milk_to_eef_pos, joint_pos, cos, sin, eef_pos, eef_quat
Javg = np.zeros((len(pos_cols), 7))
eps_q = 1e-3
for j in range(7):
    dq = np.zeros((len(samp), 7)); dq[:, j] = eps_q
    adv = advance_obs(samp, dq, carton='static').astype(np.float64)
    Javg[:, j] = ((adv[:, pos_cols] - samp[:, pos_cols].astype(np.float64)) / eps_q).mean(0)
def make_anticip(Wd, tau, include_grip=True):
    Wn = {k: v.copy() for k, v in Wd.items()}
    vcols = list(range(35, 42))
    # normalised: x_p += (J tau v)/sd_p ; v = mu_v + sd_v x_v
    M = (Javg * tau) / osd[pos_cols][:, None]                 # (npos, 7): raw v -> normalised pos shift
    Wn['W0'][:, vcols] = Wd['W0'][:, vcols] + (Wd['W0'][:, pos_cols] @ M) * osd[vcols][None, :]
    Wn['b0'] = Wd['b0'] + Wd['W0'][:, pos_cols] @ (M @ om[vcols])
    if include_grip:
        for p, v in ((60, 62), (61, 63)):
            Wn['W0'][:, v] = Wn['W0'][:, v] + Wd['W0'][:, p] * tau * osd[v] / osd[p]
            Wn['b0'] = Wn['b0'] + Wd['W0'][:, p] * tau * om[v] / osd[p]
    return Wn
# check the linearised anticipation edit against the exact advanced observation
WA = make_anticip(W, 0.1)
tsamp = obs_tg[:, 10:200:3].reshape(-1, 64)
exact = pol(advance_obs(tsamp, 0.1 * tsamp[:, JV].astype(np.float64), carton='static', dgrip=0.1 * tsamp[:, 62:64].astype(np.float64)))
lin = policy_forward(WA, tsamp)[5]; base_ = pol(tsamp)
print('anticipation edit (tau=0.1 s): mean |change of output| exact advance', np.round(np.abs(exact - base_).mean(), 3), ' linearised edit', np.round(np.abs(lin - base_).mean(), 3), ' corr of changes', np.round(np.corrcoef((exact - base_).ravel(), (lin - base_).ravel())[0, 1], 3))

cands = {'original': W, 'A1 vel/0.71': make_velread(W, 0.71), 'A1 vel/0.65': make_velread(W, 0.65), 'A1 vel/0.78': make_velread(W, 0.78),
         'A2 grip bias -0.45': make_bias(W, 0.45), 'A2 grip bias -0.9': make_bias(W, 0.9),
         'A3 anticipate 2 steps': WA, 'A4 arm gain x1.41': make_armgain(W, 1 / 0.71)}

ts_f = np.arange(6, 480); A_f = obs_tg[:, ts_f].reshape(-1, 64); B_f = obs_tg[:, ts_f + 2].reshape(-1, 64)
first_g_f = np.where(tg['phases'][:, :, 1].any(1), np.argmax(tg['phases'][:, :, 1], 1), 500)
before_f = (ts_f[None, :] < (first_g_f[:, None] - 2)).reshape(-1)
ref_f_raw = pol(Xread(B_f)); ref_f = np.clip(ref_f_raw, -1, 1)

rows = []
for nm, Wc in cands.items():
    o_tg = outs_of(Wc, obs_tg); o_tr = outs_of(Wc, obs_tr)
    o_start = policy_forward(Wc, Otg_s)[5]                      # start-state pairs (fingers open/still), reference ref_s (training original)
    o_m = policy_forward(Wc, O_tg)[5]
    rel = []
    for e in range(20):
        r0 = release_info(obs_tg, base_out, tg['phases'], e); r1 = release_info(obs_tg, o_tg, tg['phases'], e)
        if r0 is not None and r0[1] >= 0 and r1[1] >= 0: rel.append(r1[1] - r0[1])
    of = policy_forward(Wc, A_f)[5]
    rows.append(dict(edit=nm,
        start_grip_shift=np.mean(o_start[:, 7] - ref_s[:, 7]), start_arm_diff=np.abs(o_start[:, :7] - ref_s[:, :7]).mean(),
        tg_appr_close=(o_tg[am_tg][:, 7] > 0).mean(), tg_match_close=(o_m[:, 7] > 0).mean(),
        tg_hold_open=(o_tg[gm & ~carry][:, 7] < 0).mean(), rel_shift=np.median(rel),
        fut_arm=np.abs(np.clip(of, -1, 1) - ref_f)[before_f][:, :7].mean(), fut_grip_sign=(np.sign(of[:, 7]) == np.sign(ref_f_raw[:, 7]))[before_f].mean(),
        tr_change=np.abs(np.clip(o_tr, -1, 1) - np.clip(bt_all, -1, 1)).mean(), tr_appr_close=(o_tr[am_tr][:, 7] > 0).mean(),
        tr_pregrasp_close=(o_tr[clm][:, 7] > 0).mean(), tr_hold_open=(o_tr[gmt & ~carryt][:, 7] < 0).mean(),
        tr_sat=(np.abs(o_tr[:, :150, :7]) >= 1).mean()))
df = pd.DataFrame(rows).set_index('edit')
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
print(df.round(3).to_string())
print('\ntraining references: approach close share 0.188, matched-approach close share 0.10, hold open share 0.043, pre-grasp close share 0.862')
```