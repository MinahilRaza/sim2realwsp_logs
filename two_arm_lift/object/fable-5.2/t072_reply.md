HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 71 shows the result is flat over a wide range of robot1's gamma. Between 1.0 and 1.97 the "both entered" share in the target stays at 0.72 to 0.79 and the clean-touchdown share of both arms at 0.57 to 0.63, with training at 0.68 to 0.74. Lower values keep more of robot1's original performance in the steepest positive-yaw bin (0.38 to 0.44 at gamma 1.5 or below, against 0.12 to 0.19 at 1.7 or above) and cost nothing at negative yaw, where robot1 still reaches 1.00. This matches the physical picture: robot1 needs the delay only where its own early drive is weak, so the cancellation should be matched to that weak-drive regime rather than to the overall median. I will therefore set robot1's gamma from its median early drive over the negative-yaw starts in the target, the regime where its approach fails, and keep robot0's at the target-calibrated value. This run computes that per-yaw early drive for both robots on all 100 target starts under B, and then checks robot0's gamma sensitivity at 2.5, 2.9 and 3.3 with robot1 fixed. If robot0's results are flat between 2.5 and 3.3 and the negative-yaw drive of robot1 comes out near 1.5, I will adopt (2.9, about 1.5) as the final delay strengths.

```python
PfB_T = free_rollout_freeze(lambda o: policy_act(W_B, o.astype(np.float32)), init_T, 14, 0.084, freeze=False)[0]
pcB_T = preclip_of(W_B, PfB_T[:, 3:11]).reshape(100, 8, 16); phB_T = phiB(Hf(PfB_T[:, 3:11], W_B)).reshape(100, 8)
print('TARGET starts under B, steps 3-10 (before any touchdown): early shoulder pre-clip / projection by yaw bin')
for lo_, hi_ in ybins:
    m_ = (yr_tr >= lo_) & (yr_tr < hi_)
    print(f'  yaw [{lo_:+d},{hi_:+d}) n={m_.sum():2d}: r0 {np.median(pcB_T[m_][..., 1]):+.2f}  r1 {np.median(pcB_T[m_][..., 9]):+.2f}  phi {np.median(phB_T[m_]):.2f}')
neg = yr_tr < 0
g1_neg = float(np.median(pcB_T[neg][..., 9]) / np.median(phB_T[neg])); g0_all = float(np.median(pcB_T[..., 1]) / np.median(phB_T))
print(f'robot1 gamma from negative-yaw target starts: {g1_neg:.3f} (all starts: {np.median(pcB_T[..., 9]) / np.median(phB_T):.3f}); robot0 gamma from all target starts: {g0_all:.3f} (recorded 20 seeds: {g_tcal[0]:.3f})')
g_final = {0: g0_all, 1: g1_neg}
VAR2 = {'final (g0_all, g1_neg)': g_final, 'g0=2.5': {0: 2.5, 1: g1_neg}, 'g0=3.3': {0: 3.3, 1: g1_neg}, 'g0 x0.85,g1 x0.85': {0: 0.85 * g0_all, 1: 0.85 * g1_neg}, 'g0 x1.15,g1 x1.15': {0: 1.15 * g0_all, 1: 1.15 * g1_neg}}
for nm, g_ in VAR2.items():
    Wv = edit_shoulder_dir(W_B, d_B, mref_B, g_)
    fz = eval_cand(nm + ' [freeze]', Wv, show=False); ct = contact_eval(nm, Wv, show=False); OUT[nm] = (fz, ct)
    line = f'{nm:22s} ({g_[0]:.2f},{g_[1]:.2f})'
    for env in ('TARGET', 'TRAIN'):
        c0, c1 = fz[env]['clean']; e0 = ct[env]['t_enter'][0] >= 0; e1 = ct[env]['t_enter'][1] >= 0
        nd0 = np.mean(fz[env]['td'][0]['t'] < 0); nd1 = np.mean(fz[env]['td'][1]['t'] < 0)
        line += f' | {env}: clean {c0.mean():.2f}/{c1.mean():.2f} both {(c0 & c1).mean():.2f}; entered {e0.mean():.2f}/{e1.mean():.2f} both {(e0 & e1).mean():.2f}; t_enter med {np.median(ct[env]["t_enter"][0][e0]):.0f}/{np.median(ct[env]["t_enter"][1][e1]):.0f}; not down {nd0:.2f}/{nd1:.2f}'
    print(line)
    print(f'      TARGET entered by yaw: {cr_yaw(ct)}')
```