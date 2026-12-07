HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy starts a saturated, feed-forward shoulder descent at step 0 and relies on it taking about 25 steps to reach the handle bars, the time the feedback-steered joints need to align the gripper; in the target the bars are reached after about 12-15 steps with the gripper still about 5 cm inside the handle bar, so the fingers land on the rim or a bar and stay pressed there; and because grasp and hold heights are regulated from the robot's own joint angles, the pot ends about 2.8 cm lower relative to the success line.

The counterfactual twins show that the hidden state does encode horizontal misalignment almost linearly (projection 1.0, 0.74, 0.50, 0.26, 0.0 for 0 to 100% alignment), and that this code falls when the gripper is raised, which would be self-stabilising. But the pure misalignment directions are unusable as shoulder edits: the class difference is small, so the normalised direction is long and picks up large unrelated variation later (projection spread of -0.2 to 0.55 in the hold for robot0 and -0.8 to 0.4 for robot1), which would inject shoulder commands of one to two units during lift and hold. The phase direction used so far has the opposite profile: quiet later (about 0.2 rms) but with a height component that makes over-strength self-reinforcing. The targeted repair is to remove that height component: project out of the phase direction the hidden-state change produced by raising both grippers at early-approach states, so that rising no longer increases the hold-back. I will build that height-neutral direction, check its values on raised states, on aligned hovering twins (where the shoulder should be released) and in late phases, and repeat the strength test; a flatter response with no stuck episodes at 1.15 and 1.3 would confirm the diagnosis of the sensitivity.

```python
def make_dir2(m_hi, m_lo, ortho_vecs):
    """direction along (m_hi - m_lo), orthogonalised (Gram-Schmidt) against the given difference vectors, normalised so that phi(m_hi)=1, phi(m_lo)=0"""
    d = m_hi - m_lo; B = []
    for v in ortho_vecs:
        v = v.copy()
        for bvec in B: v = v - (v @ bvec) * bvec
        if np.linalg.norm(v) > 1e-9: B.append(unit(v))
    for bvec in B: d = d - (d @ bvec) * bvec
    return d / (d @ (m_hi - m_lo))

# height direction at early-approach states: both grippers raised by 4 cm (exact IK, everything else equal)
O_up = move_robot(move_robot(OA, 0, np.array([0, 0, 0.04])), 1, np.array([0, 0, 0.04])); m_up = h1_of(O_up).mean(0)
O_dn = move_robot(move_robot(OA, 0, np.array([0, 0, -0.03])), 1, np.array([0, 0, -0.03])); m_dn = h1_of(O_dn).mean(0)
d_n = make_dir2(m_early, m_close, [m_lift - m_close, m_hold - m_close, m_up - m_early])
print('check d_c2 reproduces:', np.abs(make_dir2(m_early, m_close, [m_lift - m_close, m_hold - m_close]) - d_c2).max())
print(f'|d_c2| = {np.linalg.norm(d_c2):.3f}, |d_n| = {np.linalg.norm(d_n):.3f}, cos = {d_n @ d_c2 / np.linalg.norm(d_n) / np.linalg.norm(d_c2):.2f}')

# aligned hovering twins: both robots aligned at early height, zero joint velocity/acceleration, fingers fully open
OBB = aligned_twin(aligned_twin(OA, EPI, 0), EPI, 1)
OH = OBB.copy()
for r in (0, 1):
    OH[:, F[f'robot{r}_joint_vel']] = 0; OH[:, F[f'robot{r}_joint_acc']] = 0; OH[:, 65 + 50*r] = 0.0395; OH[:, 66 + 50*r] = -0.0395; OH[:, 67 + 50*r] = 0; OH[:, 68 + 50*r] = 0
OMH = OA.copy()      # misaligned hovering (zero velocity, fingers open), for comparison
for r in (0, 1):
    OMH[:, F[f'robot{r}_joint_vel']] = 0; OMH[:, F[f'robot{r}_joint_acc']] = 0; OMH[:, 65 + 50*r] = 0.0395; OMH[:, 66 + 50*r] = -0.0395; OMH[:, 67 + 50*r] = 0; OMH[:, 68 + 50*r] = 0
for name, d in (('d_c2 (phase)', d_c2), ('d_n (phase, height-neutral)', d_n)):
    phi = lambda O: (h1_of(O) - m_close) @ d
    print(f'\n{name}: phi on early states {np.median(phi(OA)):+.2f}; raised 4 cm {np.median(phi(O_up)):+.2f}; lowered 3 cm {np.median(phi(O_dn)):+.2f}; misaligned hovering {np.median(phi(OMH)):+.2f}; aligned twins (moving) {np.median(phi(OBB)):+.2f}; aligned hovering twins pct 5/50/95 {np.percentile(phi(OH), [5, 50, 95]).round(2)}')
    pcH = preclip(W_orig, OH)
    for r in (0, 1):
        resid = pcH[:, 8*r+1] - med_early[r] * phi(OH)
        print(f'   robot{r}: aligned hovering twins: original shoulder pre-clip median {np.median(pcH[:, 8*r+1]):+.2f}; after subtracting gamma*phi (x1.0): pct 5/25/50 {np.percentile(resid, [5, 25, 50]).round(2)}, share > 0.3: {(resid > 0.3).mean():.2f}')
    ph = (H1_tr - m_close) @ d
    print('   late-phase projection pct 5/50/95: ' + '; '.join(f'{k} {np.percentile(ph[(tr_s if k in ("lift50-90", "hold150+") else np.arange(100))][:, sl], [5, 50, 95]).round(2)}' for k, sl in tsl.items() if k in ('t25-30', 't35-40', 't41-50', 'lift50-90', 'hold150+')))

print('\nstrength test with the height-neutral direction (with B): TARGET (b=0.084) | TRAIN (b=0.07), 150 steps')
for mult in (0.85, 1.0, 1.15, 1.3):
    gm = {r: mult * med_early[r] for r in (0, 1)}
    Wm = edit_shoulder_dir(W_B, d_n, m_close, gm)
    Pm, Am = free_rollout(lambda o, Wm=Wm: policy_act(Wm, o), init_T, 150); rm = {r: touchdown(Pm, r, 0.084) for r in (0, 1)}
    Pt, At = free_rollout(lambda o, Wm=Wm: policy_act(Wm, o), obs_tr[:, 0], 150); rt = {r: touchdown(Pt, r, 0.07) for r in (0, 1)}
    print(f'delay x{mult}: TARGET clean r0 {np.nanmean(rm[0]["sd"] > 0.004):.2f} r1 {np.nanmean(rm[1]["sd"] > 0.004):.2f}, both {np.mean((rm[0]["sd"] > 0.004) & (rm[1]["sd"] > 0.004)):.2f}; t_touch med {np.median(rm[0]["t"][rm[0]["t"]>=0]):.0f}/{np.median(rm[1]["t"][rm[1]["t"]>=0]):.0f}; not down {(rm[0]["t"] < 0).mean():.2f}/{(rm[1]["t"] < 0).mean():.2f}; rise mm med {np.median(Pm[:, :, 56].max(1) - Pm[:, 0, 56])*1000:.0f}/{np.median(Pm[:, :, 106].max(1) - Pm[:, 0, 106])*1000:.0f}'
          f' | TRAIN clean r0 {np.nanmean(rt[0]["sd"] > 0.004):.2f} r1 {np.nanmean(rt[1]["sd"] > 0.004):.2f}, both {np.mean((rt[0]["sd"] > 0.004) & (rt[1]["sd"] > 0.004)):.2f}; t_touch med {np.median(rt[0]["t"][rt[0]["t"]>=0]):.0f}/{np.median(rt[1]["t"][rt[1]["t"]>=0]):.0f}; not down {(rt[0]["t"] < 0).mean():.2f}/{(rt[1]["t"] < 0).mean():.2f}')
```