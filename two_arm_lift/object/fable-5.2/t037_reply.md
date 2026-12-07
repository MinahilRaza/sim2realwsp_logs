HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy starts a saturated, feed-forward shoulder descent at step 0 and relies on it taking about 25 steps to reach the handle bars, the time the feedback-steered joints need to align the gripper; in the target the bars are reached after about 12-15 steps with the gripper still about 5 cm inside the handle bar, so the fingers land on the rim or a bar and stay pressed there; and because grasp and hold heights are regulated from the robot's own joint angles, the pot ends about 2.8 cm lower relative to the success line.

The joint offset for a 2.8 cm lower gripper is dominated by the three pitch joints and is fairly constant across postures (shoulder about +0.086 to +0.095 rad, elbow +0.02 to +0.03, wrist +0.06 to +0.07); one fixed offset per arm reproduces the intended shift to 3-5 mm rms in approach, grasp and lift and 5-11 mm in the hold, which is adequate for a 28 mm correction. I will now construct component B as a weight edit without saving it yet: a rank-one change of W0 in the columns for pot z and the two handle z inputs plus a bias, so that every first-layer unit sees the joint angles, their cos/sin, the gripper heights and the pot and handle heights shifted in proportion to the pot-size signal (0 for the training pot, 1 for the target pot). The checks I expect it to pass are: on all training observations the actions are essentially unchanged; on target observations the actions match the original network run on the exact vertically shifted observations; in the predictor, delay plus this edit reproduces the 81%/77% clean touchdowns of the exact version on target starts; and on recorded target hold states it asks for more upward motion.

```python
def build_B(W, scale=1.0, db=DB):
    """Component B: size-proportional vertical re-reading. x' = x + s(x) * S with s = ((h0z+h1z)/2 - pot_z - 0.06)/0.014.
    Implemented as W0' = W0 + (W0 S_n) a^T, b0' = b0 + (W0 S_n) s0. Only W0 columns 2, 9, 12 and b0 change."""
    S = np.zeros(119)
    S[2] = -db; S[9] = -2 * db; S[12] = -2 * db                     # pot centre z, handle z (training-pot values for the same handle clearance)
    for r in (0, 1):
        S[F[f'robot{r}_eef_pos']][2] = 0                            # (placeholder, set below with explicit index)
    S[56] = -2 * db; S[106] = -2 * db                               # gripper heights
    for r in (0, 1):
        jp = F[f'robot{r}_joint_pos']; jc = F[f'robot{r}_joint_pos_cos']; js = F[f'robot{r}_joint_pos_sin']
        S[jp] = DQ_REF[r]; S[jc] = -np.sin(QREF[r]) * DQ_REF[r]; S[js] = np.cos(QREF[r]) * DQ_REF[r]
    S = S * scale
    Sn = S / sd
    a = np.zeros(119); a[9] = 0.5 * sd[9] / db; a[12] = 0.5 * sd[12] / db; a[2] = -sd[2] / db
    s0 = (0.5 * mu[9] + 0.5 * mu[12] - mu[2] - 0.06) / db
    v = W['W0'] @ Sn
    Wn = {k: x.copy() for k, x in W.items()}
    Wn['W0'] = W['W0'] + np.outer(v, a); Wn['b0'] = W['b0'] + v * s0
    return Wn, S

W_B, S_B = build_B(W_orig)
s_of = lambda o: (0.5 * (o[..., 9] + o[..., 12]) - o[..., 2] - 0.06) / DB
print('size signal s: train pct 0.1/50/99.9:', np.percentile(s_of(obs_tr), [0.1, 50, 99.9]).round(3), ' target:', np.percentile(s_of(obs_tg), [0.1, 50, 99.9]).round(3))
print('changed W0 columns:', np.where(np.abs(W_B['W0'] - W_orig['W0']).max(0) > 0)[0], ' |dW0| max', np.abs(W_B['W0'] - W_orig['W0']).max().round(3), ' |db0| max', np.abs(W_B['b0'] - W_orig['b0']).max().round(3), ' (|W0| max', np.abs(W_orig['W0']).max().round(3), ')')

# (1) training observations: actions unchanged?
aB_tr = policy_act(W_B, obs_tr.reshape(-1, 119)); a0_tr = act_tr.reshape(-1, 16)
print('(1) TRAIN obs: rms action change', np.sqrt(((aB_tr - a0_tr)**2).mean()).round(4), ' max', np.abs(aB_tr - a0_tr).max().round(3), ' share of steps with any |change|>0.1:', (np.abs(aB_tr - a0_tr).max(1) > 0.1).mean().round(4))
# (2) target observations: edited network vs original network on exact vertically shifted observations
sub = obs_tg[:, ::5]
a_exact = policy_act(W_orig, virt_zonly(sub).reshape(-1, 119)); a_aff = policy_act(W_B, sub.reshape(-1, 119)); a_raw = policy_act(W_orig, sub.reshape(-1, 119))
print('(2) TARGET obs: rms |affine edit - exact shift| =', np.sqrt(((a_aff - a_exact)**2).mean()).round(3), ' vs rms |exact shift - raw| =', np.sqrt(((a_exact - a_raw)**2).mean()).round(3), ' ; sign agreement of gripper cmds', ((np.sign(a_aff[:, [7, 15]]) == np.sign(a_exact[:, [7, 15]])).mean()).round(3))
tt = np.arange(0, 500, 5)
for name, m in (('t<40', tt < 40), ('t 40-150', (tt >= 40) & (tt < 150)), ('t>=150', tt >= 150)):
    A1 = a_aff.reshape(20, -1, 16)[:, m]; A2 = a_exact.reshape(20, -1, 16)[:, m]; A3 = a_raw.reshape(20, -1, 16)[:, m]
    print(f'      {name}: rms affine-vs-exact {np.sqrt(((A1 - A2)**2).mean()):.3f}; rms exact-vs-raw {np.sqrt(((A2 - A3)**2).mean()):.3f}')
# (3) predictor: A + B(affine) on target starts; A + B on training starts
W_AB = edit_shoulder_dir(W_B, d_c2, mref_c2, gam0)
P_ab, A_ab = free_rollout(lambda o: policy_act(W_AB, o), init_T, 90); res_ab = td_summary('(3) A + B(affine) TARGET starts', P_ab, 0.084)
for r in (0, 1): print(f'   r{r}: never down within 90 steps {(res_ab[r]["t"] < 0).mean():.2f}')
P_abt, _ = free_rollout(lambda o: policy_act(W_AB, o), obs_tr[:, 0], 90); res_abt = td_summary('(3) A + B(affine) TRAIN starts (b=0.07)', P_abt, 0.07)
P_bt, _ = free_rollout(lambda o: policy_act(W_B, o), init_T, 60); _ = td_summary('    B(affine) alone, TARGET starts', P_bt, 0.084)
# (4) hold states in target: more upward command?
oh = obs_tg[succ_i][:, 300::10]
i0a, i1a, g0a, g1a = intended(W_orig, oh); i0b, i1b, g0b, g1b = intended(W_B, oh)
print(f'(4) TARGET hold states: intended vertical offset original r0 {np.median(i0a[..., 2])*1000:+.1f} r1 {np.median(i1a[..., 2])*1000:+.1f} mm -> with B r0 {np.median(i0b[..., 2])*1000:+.1f} r1 {np.median(i1b[..., 2])*1000:+.1f} mm; gripper cmd share>0: {(g0b > 0).mean():.2f} {(g1b > 0).mean():.2f}')
```