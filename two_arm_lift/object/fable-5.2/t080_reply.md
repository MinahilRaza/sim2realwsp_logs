HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 79 quantifies the lone-pull effect with recorded pot responses. A single arm pulling at 10 to 15 mm/step tilts the pot by about 0.6 to 1.3 degrees per 10 steps, and at 15 to 20 mm/step by about 2 degrees per 10 steps. Under the final weights the lone arm's pull in the target has a median of 8.8 mm/step and exceeds 15 in 29% of such states (original: median -4.5, 9% above 15). With the delay the usual wait for the second arm is only about 12 steps, so the typical consequence is a tilt of 1 to 3 degrees, which is acceptable; it becomes relevant only when the second arm stalls for a long time. Before accepting that, I want to know whether this extra pull is inherent in reading the scene 2.8 cm lower or an overshoot of B's constant joint shift. This run computes the lone arm's intended motion on the exact inverse-kinematics virtual states and compares it with B and with B variants whose constant joint shift is taken from the grasp-phase mean. If the exact re-reading gives about the same pull as B, the effect is genuine and I keep B. If B overshoots the exact value by several mm/step and a grasp-phase constant removes the overshoot while keeping the hold raise, I will switch to that constant.

```python
m_l1 = g_tg[:, :, 1] & ~g_tg[:, :, 0] & (hgt_t < 0.02) & (T_ < 150)
X_l1 = obs_tg[m_l1]; rng = np.random.default_rng(4); X_l1s = X_l1[rng.choice(len(X_l1), min(500, len(X_l1)), replace=False)]
sv_ = np.median(s_sig(X_l1s.astype(float)))
X_ex = exact_z_virtual(X_l1s, dz=0.028 * sv_, dpot=0.014 * sv_)
def rep_lone(nm, iz0, iz1, pc):
    print(f'  {nm:34s}: r1 intended dz median {np.median(iz1)*1000:+.1f} (p25 {np.percentile(iz1, 25)*1000:+.1f}, p75 {np.percentile(iz1, 75)*1000:+.1f}) | r1 shoulder {np.median(pc[:, 9]):+.2f} elbow {np.median(pc[:, 11]):+.2f} wrist {np.median(pc[:, 13]):+.2f} grip {np.median(pc[:, 15]):+.2f} | r0 (approaching) shoulder {np.median(pc[:, 1]):+.2f}, intended dz {np.median(iz0)*1000:+.1f}')
print(f'TARGET, robot1 grasping alone, pot on table, t<150 (n={len(X_l1s)}, s median {sv_:.2f})')
for nm, Wx, X in (('original', W_orig, X_l1s), ('exact virtual (orig weights)', W_orig, X_ex), ('B stored', W_B, X_l1s)):
    i0, i1, _, _ = intended(Wx, X.astype(np.float32)); rep_lone(nm, i0[..., 2], i1[..., 2], preclip_of(Wx, X))
# grasp-phase constants: mean true shift over lone-grasp and both-grasped-on-table states
Xg_all = np.concatenate([X_l1s, obs_tg[M_tg['grasp']]])
dq_g = {r: true_dq(Xg_all, r).mean(0) for r in (0, 1)}
print('grasp-phase mean true shift r0', np.round(dq_g[0], 4), 'r1', np.round(dq_g[1], 4))
W_Bg = build_B_var(W_orig, dq_g)
i0, i1, _, _ = intended(W_Bg, X_l1s); rep_lone('B with grasp-phase constant', i0[..., 2], i1[..., 2], preclip_of(W_Bg, X_l1s))
for sc in (0.5, 0.75):
    Wsc = build_B(W_orig, scale=sc)[0]; i0, i1, _, _ = intended(Wsc, X_l1s); rep_lone(f'B stored, strength x{sc}', i0[..., 2], i1[..., 2], preclip_of(Wsc, X_l1s))
print('TRAIN reference, robot1 grasping alone (t<150):')
m_l1r = tr['phases'][:, :, 3].astype(bool) & ~tr['phases'][:, :, 2].astype(bool) & ((obs_tr[:, :, 2] - 0.87) < 0.02) & (T_ < 150)
Xr = obs_tr[m_l1r]; i0, i1, _, _ = intended(W_orig, Xr); rep_lone('original (train states)', i0[..., 2], i1[..., 2], preclip_of(W_orig, Xr))
# where does robot1 hold its handle in these states (relative to handle site) in target vs train
for lab, X, b in (('TARGET', X_l1s, 0.084), ('TRAIN ', Xr, 0.07)):
    rp_ = rel_path(X[None].astype(float), 1, b)[0] * 1000; print(f'  {lab} lone-grasp r1 gripper rel. handle (x,y,z) median ({np.median(rp_[:, 0]):+.0f},{np.median(rp_[:, 1]):+.0f},{np.median(rp_[:, 2]):+.0f}); own handle height above rest mm median {np.median(X[:, 12] - (0.8 + 2*b - 0.01))*1000:+.1f}; finger opening mm {np.median(X[:, 115])*1000:.0f}')
```