HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's approach is a saturated, feed-forward shoulder descent with the other joints steering by feedback, all referenced to the training handle height; in the target the fingers reach bar-top height about 10 steps early with the gripper still about 5 cm inside the handle bar, land on the rim or a bar and stay pressed there, and the absolute hold height leaves little lift clearance.

The kinematics settle one question for good: without the shoulder the position Jacobian is almost rank two (singular values 0.65, 0.46, 0.004-0.025), because elbow and wrist move the gripper along nearly the same forward-and-up line. The shoulder is the only joint that can change gripper height independently, so no re-reading of the other joints can raise the path, and the earlier divergent solves were a symptom of that. The descent rate is the shoulder rate, and the fix for the approach has to reduce or delay the shoulder's descent drive before touchdown while leaving its lifting role alone. Since a per-output asymmetric cap is not expressible by re-weighting and a subtraction is sensitive to the varying saturation depth, the honest way to judge a direction-based reduction is to run it closed-loop in the validated predictor and look for the failure modes I worry about: deadlock (never descending), reversal, and how the touchdown clearance changes. I will apply, as a trial that is not saved, the reduction along the "early approach against closing, lift and hold projected out" direction to the two shoulder rows at a few strengths and report touchdown statistics, the share of episodes that never come down within 90 steps, and the modified shoulder command on recorded near-grasp, lift and hold states.

```python
d_c2, mref_c2 = DIRS['ec2 early-close, lift&hold flat']

def edit_shoulder_dir(W, dvec, mref, gammas):
    """trial edit: shoulder_r' = shoulder_r - gamma_r * dvec.(h1 - mref)   (rows 1 and 9 of W2, and b2)"""
    Wn = {k: v.copy() for k, v in W.items()}
    for r in (0, 1):
        j = 8*r + 1
        Wn['W2'][j] = W['W2'][j] - gammas[r] * dvec
        Wn['b2'][j] = W['b2'][j] + gammas[r] * (dvec @ mref)
    return Wn

med_early = {0: np.median(pc_tr[:, 3:13, 1]), 1: np.median(pc_tr[:, 3:13, 9])}
print('median early-approach shoulder pre-clip:', med_early)
# per-episode mean of shoulder pre-clip over t=3..12 (is the depth variation between episodes or within?)
for r in (0, 1):
    em = pc_tr[:, 3:13, 8*r+1].mean(1); print(f'robot{r}: per-episode mean pre-clip t=3..12: pct 5/25/50/75/95 {np.percentile(em, [5, 25, 50, 75, 95]).round(2)}; within-episode std (median) {np.median(pc_tr[:, 3:13, 8*r+1].std(1)):.2f}')

def late_cmds(Wn, label):
    row = f'   {label} modified shoulder on recorded TRAIN states (median, share<0):'
    for k, sl in (('t25-30', slice(25, 31)), ('t31-34', slice(31, 35)), ('t35-40', slice(35, 41)), ('lift', slice(50, 91)), ('hold', slice(150, 500))):
        sel = tr_s if k in ('lift', 'hold') else np.arange(100)
        pc = preclip(Wn, obs_tr[sel][:, sl])
        row += f' {k}: r0 {np.median(pc[..., 1]):+.2f}/{(pc[..., 1] < 0).mean():.2f} r1 {np.median(pc[..., 9]):+.2f}/{(pc[..., 9] < 0).mean():.2f};'
    print(row)
    pch = preclip(Wn, obs_tr[tr_s][:, 150:]); pco = pc_tr[tr_s][:, 150:]
    print(f'      hold: rms change of shoulder command r0 {np.sqrt(np.mean((pch[..., 1] - pco[..., 1])**2)):.3f}, r1 {np.sqrt(np.mean((pch[..., 9] - pco[..., 9])**2)):.3f} (natural std {pco[..., 1].std():.2f}, {pco[..., 9].std():.2f}); max |change| in other outputs {np.abs(np.delete(pch - pco, [1, 9], axis=-1)).max():.1e}')

late_cmds(W_orig, 'ORIGINAL')
for target_level in (0.46, 0.0):
    gam_t = {r: med_early[r] - target_level for r in (0, 1)}
    Wt = edit_shoulder_dir(W_orig, d_c2, mref_c2, gam_t)
    P_e, A_e = free_rollout(lambda o, Wt=Wt: policy_act(Wt, o), init_T, 90)
    print(f'\nTRIAL direction ec2, early level {target_level}: gammas {gam_t[0]:.2f}, {gam_t[1]:.2f}; TARGET starts (raw observations), b=0.084')
    res = td_summary('  ', P_e, 0.084)
    path_summary('   path', P_e, ts=(0, 5, 10, 15, 20, 25, 30, 40))
    for r in (0, 1):
        print(f'   r{r}: never touching down within 90 steps: {(res[r]["t"] < 0).mean():.2f}; max rise above home (mm) pct 50/95: {np.percentile((P_e[:, :, 56 + 50*r].max(1) - P_e[:, 0, 56 + 50*r]) * 1000, [50, 95]).round(1)}; mean post-clip shoulder action t=3..12: {A_e[:, 3:13, 8*r+1].mean():.2f}, t=13..22: {A_e[:, 13:23, 8*r+1].mean():.2f}')
    late_cmds(Wt, 'EDITED ')
```