HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 76 shows where B's approximation error comes from. The true inverse-kinematics shift for a 2.8 cm lowering is nearly constant in the three joints that move the gripper vertically (shoulder about 0.08 to 0.11, elbow 0.00 to 0.03, wrist 0.06 to 0.12 rad), but varies by 0.02 to 0.05 rad between postures in joints 0, 2, 4 and 6. The stored constant, taken at one reference posture, is off by up to 0.04 rad in those joints at the hold posture and, for robot1, by 0.02 to 0.03 rad in joints 4 and 6 even at home. Replacing the constant with the phase-mean shift reduces the gap to the exact re-reading at home (0.28 to 0.06 rms) and in the hold (0.64 to 0.42), but not near the handle, where the within-phase spread dominates. The varying components look like swivel and wrist terms that barely move the gripper, so the question is whether the resulting output differences sit in channels that matter. This run breaks the B-minus-exact gap down per output joint for hold, lift and near-handle states. It also tests a simpler variant of B whose joint shift uses only the three vertical-plane joints (shoulder, elbow, wrist) with the posture-averaged values and zero for joints 0, 2, 4, 6. For each variant I report the gap to exact and robot1's height zero crossing. If the simpler variant matches the exact re-reading at least as well and keeps the 2.5 cm hold raise, it is the cleaner and better-justified B.

```python
jn = ['j0', 'sh', 'j2', 'el', 'j4', 'wr', 'j6', 'grip']
def per_joint_gap(lab, X, Wv):
    pE = preclip_of(W_orig, exact_z_virtual(X, dz=0.028 * np.median(s_sig(X.astype(float))), dpot=0.014 * np.median(s_sig(X.astype(float))))); pV = preclip_of(Wv, X); pO = preclip_of(W_orig, X)
    g = np.sqrt(np.mean((pV - pE)**2, 0)); e = np.sqrt(np.mean((pO - pE)**2, 0))
    print(f'  {lab:26s} gap to exact per output r0: ' + ' '.join(f'{n} {v:.2f}' for n, v in zip(jn, g[:8])) + ' | r1: ' + ' '.join(f'{n} {v:.2f}' for n, v in zip(jn, g[8:])) + f' | total {np.sqrt(np.mean((pV - pE)**2)):.2f} (no shift {np.sqrt(np.mean((pO - pE)**2)):.2f})')
# variant: joint shift only in shoulder/elbow/wrist, posture-averaged over home, grasp and hold; other joints zero
vert_dq = {}
for r in (0, 1):
    m_ = np.mean([DQ_PH[k][r] for k in ('home t0-2', 'grasp on table', 'hold')], 0); v_ = np.zeros(7); v_[[1, 3, 5]] = m_[[1, 3, 5]]; vert_dq[r] = v_
print('vertical-plane joint shift (shoulder, elbow, wrist): r0', np.round(vert_dq[0], 4), 'r1', np.round(vert_dq[1], 4))
def build_B_var(W, dq):
    S = np.zeros(119); S[2] = -DB; S[9] = -2 * DB; S[12] = -2 * DB; S[56] = -2 * DB; S[106] = -2 * DB
    for r in (0, 1):
        jp = F[f'robot{r}_joint_pos']; jc = F[f'robot{r}_joint_pos_cos']; js_ = F[f'robot{r}_joint_pos_sin']
        S[jp] = dq[r]; S[jc] = -np.sin(QREF[r]) * dq[r]; S[js_] = np.cos(QREF[r]) * dq[r]
    Sn = S / sd; a = np.zeros(119); a[9] = 0.5 * sd[9] / DB; a[12] = 0.5 * sd[12] / DB; a[2] = -sd[2] / DB
    s0 = (0.5 * mu[9] + 0.5 * mu[12] - mu[2] - 0.06) / DB; v = W['W0'] @ Sn
    Wn = {k: x.copy() for k, x in W.items()}; Wn['W0'] = W['W0'] + np.outer(v, a); Wn['b0'] = W['b0'] + v * s0
    return Wn
W_B_chk = build_B_var(W_orig, DQ_REF); print('build_B_var with DQ_REF reproduces W_B:', np.abs(W_B_chk['W0'] - W_B['W0']).max(), np.abs(W_B_chk['b0'] - W_B['b0']).max())
W_Bv = build_B_var(W_orig, vert_dq)
W_Bz = build_B_var(W_orig, {0: np.zeros(7), 1: np.zeros(7)})
for lab, X in (('hold', phase_sets['hold']), ('lift', phase_sets['lift']), ('grasp on table', phase_sets['grasp on table']), ('near handle', phase_sets['near handle (|z|<8mm, r0)']), ('approach t3-12', phase_sets['approach t3-12']), ('home', phase_sets['home t0-2'])):
    print(lab + ':')
    per_joint_gap('B (stored constant)', X, W_B); per_joint_gap('B vertical-plane joints', X, W_Bv); per_joint_gap('B without joint shift', X, W_Bz)
hold_report('TARGET recorded hold states', oh_t, (('orig', W_orig), ('B stored', W_B), ('B vertical-plane', W_Bv), ('B no joints', W_Bz)))
```