HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy starts a saturated, feed-forward shoulder descent at step 0 and relies on it taking about 25 steps to reach the handle bars, the time the feedback-steered joints need to align the gripper; in the target the bars are reached after about 12-15 steps with the gripper still about 5 cm inside the handle bar, so the fingers land on the rim or a bar and stay pressed there; and because grasp and hold heights are regulated from the robot's own joint angles, the pot ends about 2.8 cm lower relative to the success line.

Component B behaves as intended in training: no change during the approach (the pot is upright), and during lift and hold the tilt-induced offset is about 1 mm with action changes of 0.02-0.05 rms; its difference from the exact shift on target states (0.31 rms) is about three times the effect of a 5 mm height difference, so it is accurate to roughly a centimetre, acceptable for a 28 mm correction. The delay, however, is not robust in its current form: the predicted share of episodes with both touchdowns clean is 0.27, 0.44, 0.65 and 0.43 at 0.7, 0.85, 1.0 and 1.15 times the early drive, and at 1.15 some episodes never come down (18% and 5%). That sharp peak means the "early against closing" direction fades partly with height, so holding the shoulder back too strongly feeds on itself. A robust version should release the shoulder when the gripper is horizontally aligned, whatever its height. I can isolate that signal with counterfactual states: for each early-approach state, a twin in which one gripper is already in its aligned touchdown posture but raised to the same height, everything else equal. The mean difference in the second hidden layer between the pairs is a misalignment direction per arm. I will build these directions, project out closing, lift and hold as before, and check how the projection behaves with partial alignment, with height, along recorded approaches and in late phases.

```python
def aligned_twin(obsA, ep_idx, r, frac=1.0, dz_extra=0.0):
    """twin of early state(s) obsA [n,119] (episodes ep_idx): robot r's posture moved a fraction `frac` of the way (joint space) to its own
    touchdown posture raised to the same gripper height (+dz_extra); velocities, accelerations, finger state, pot and other robot unchanged"""
    o = obsA.copy()
    tt = rec_a[r]['t'][ep_idx]
    q_td = obs_tr[ep_idx, tt][:, F[f'robot{r}_joint_pos']].astype(float)
    zA = obsA[:, 56 + 50*r]; z_td = obs_tr[ep_idx, tt][:, 56 + 50*r]
    dzv = np.zeros((len(ep_idx), 3)); dzv[:, 2] = zA - z_td + dz_extra
    qB = ik_shift(q_td, r, dzv)
    qA = obsA[:, F[f'robot{r}_joint_pos']].astype(float)
    qf = qA + frac * (qB - qA)
    p = rebuild_robot_fields(o, r, qf, obsA[:, F[f'robot{r}_eef_quat']])
    o[:, F[f'gripper{r}_to_handle{r}']] = o[:, F[f'handle{r}_xpos']] - p
    return o

h1_of = lambda o: policy_forward(W_orig, o.reshape(-1, 119))[4]
ts_early = np.arange(3, 13)
EPI = np.repeat(np.arange(100), len(ts_early)); TT = np.tile(ts_early, 100)
OA = obs_tr[EPI, TT]
HA = h1_of(OA); mA = HA.mean(0)
MIS = {}
for r in (0, 1):
    OB = aligned_twin(OA, EPI, r); HB = h1_of(OB); mB = HB.mean(0)
    # sanity of the twin: horizontal distance of gripper to its own touchdown xy, height difference
    tdxy = obs_tr[EPI, rec_a[r]['t'][EPI]][:, [54 + 50*r, 55 + 50*r]]
    print(f'robot{r}: twin check: horizontal distance to touchdown xy (mm) A {np.median(np.linalg.norm(OA[:, [54+50*r, 55+50*r]] - tdxy, axis=1))*1000:.1f} -> B {np.median(np.linalg.norm(OB[:, [54+50*r, 55+50*r]] - tdxy, axis=1))*1000:.2f}; height change {np.abs(OB[:, 56+50*r] - OA[:, 56+50*r]).max()*1000:.2f} mm; joint change mean |dq| {np.abs(OB[:, F[f"robot{r}_joint_pos"]] - OA[:, F[f"robot{r}_joint_pos"]]).mean(0).round(3)}')
    pcB = preclip(W_orig, OB)
    print(f'   shoulder pre-clip in aligned-high twins: median {np.median(pcB[:, 8*r+1]):+.2f} (5% {np.percentile(pcB[:, 8*r+1], 5):+.2f}); in originals {np.median(preclip(W_orig, OA)[:, 8*r+1]):+.2f}')
    d = make_dir(mA, mB, [m_close, m_lift2, m_hold2]); d_raw = make_dir(mA, mB, [])
    MIS[r] = dict(d=d, mref=mB, d_raw=d_raw, HB=HB)
    print(f'   |mA - mB| = {np.linalg.norm(mA - mB):.2f}; |d| = {np.linalg.norm(d):.3f} (raw {np.linalg.norm(d_raw):.3f}); cos(d, d_c2) = {d @ d_c2 / np.linalg.norm(d) / np.linalg.norm(d_c2):.2f}; W2 shoulder row . d/|d|^2 = {W2o[8*r+1] @ d / (d @ d):+.2f}')
    phi = lambda H, d=d, mB=mB: (H - mB) @ d
    # partial alignment and height dependence
    row = '   phi vs alignment fraction (0, .25, .5, .75, 1): ' + ' '.join(f'{np.median(phi(h1_of(aligned_twin(OA, EPI, r, frac=f)))):+.2f}' for f in (0, 0.25, 0.5, 0.75, 1.0))
    row += ' | aligned twin at height +3cm / -3cm: ' + ' '.join(f'{np.median(phi(h1_of(aligned_twin(OA, EPI, r, dz_extra=dz)))):+.2f}' for dz in (0.03, -0.03))
    oAup = move_robot(OA, r, np.array([0, 0, 0.04])); row += f' | misaligned original raised 4 cm: {np.median(phi(h1_of(oAup))):+.2f}'
    print(row)
    ph_tr = phi(H1_tr)
    print('   along recorded TRAIN episodes, phi pct 5/50/95: ' + '; '.join(f'{k} {np.percentile(ph_tr[(tr_s if k in ("lift50-90", "hold150+") else np.arange(100))][:, sl], [5, 50, 95]).round(2)}' for k, sl in tsl.items()))
```