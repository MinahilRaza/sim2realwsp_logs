HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy starts a saturated, feed-forward shoulder descent at step 0 and relies on it taking about 25 steps to reach the handle bars, the time the feedback-steered joints need to align the gripper; in the target the bars are reached after about 12-15 steps, with the gripper still about 5 cm inside the handle bar, so the fingers land on the rim or a bar and stay pressed there, and the absolute hold height leaves little lift clearance.

The closed-loop trial of the direction-based shoulder change is encouraging and corrects my worries: there is no deadlock (every one of the 100 predicted target approaches comes down within 90 steps), the change acts as a delay of the descent (the gripper first rises a few centimetres while the other joints align, then descends), and the predicted share of clean touchdowns rises from 24% and 49% to 53% and 69% when the early drive is reduced to 0.46, and to 70% and 76% when the early feed-forward drive is cancelled completely, which is the training level for robot0 (70%) and close to it for robot1 (87-92%). On recorded training states the shoulder command near the grasp, in the lift and in the hold changes little in the median (for example lift -0.88 vs -0.92), although the hold command picks up about 0.2 rms of extra variation. Before refining this, I want the second component understood: what the hold-height regulation reads, so the lift can be raised by the missing 2.8 cm. I will save notes, then measure on recorded hold states how the intended vertical motion of both arms responds to lowering the perceived handle height, pot height, and the robot's own perceived height.

```python
notes = """# NOTES (kept across restarts)
## Diagnosis (runs 1-33)
- TARGET GEOMETRY (exact, constant): pot body half-size 0.084 (train 0.07). Pot centre rests at z=0.884 (train 0.870).
  Handle sites in pot frame (0, +-0.169, 0.074) (train (0, +-0.1549, 0.060)) -> handles +2.8 cm in world z at rest, +1.4 cm radially,
  spacing 0.338 (train 0.310). Rim/bar top world z 0.968 (train 0.94). Pot bottom is 0.158 below handle site (train 0.13).
- Failure 1 (9/10 recorded failures): open gripper STALLS ~2 cm above / 5 cm inside the handle bar (eef z~0.977): fingertip (1 cm below pad centre)
  rests on rim or bar tops; shoulder keeps pushing (action +1, pre-clip ~3.3 r0 / 2.4 r1), no motion. Touchdown happens at step ~15 instead of 25.
- Failure 2: hold height absolute (handle z ~1.08-1.09 both envs) -> target pot bottom ~12 cm (train 14.3); seed 11 ends at 9.7 cm.
- Approach structure: shoulder (joint 1) saturated +1 in 95-100% of approach steps = the descent (only joint that changes height independently:
  without it the position Jacobian is ~rank 2). Other joints feedback-steer horizontally (rate tracks distance, corr 0.8-0.9).
  Shoulder travel home->touchdown 0.20 rad train, 0.092 rad target (ratio 0.46). Gripper action: only SIGN matters (integrator 0.2/step).
- Tools built (must be re-run after restart): panda_fk/fk_eef/jac_pos (DH remembered, validated 0.08 mm), ik_shift, free-space predictor
  free_rollout (joint recurrence RESP + finger model GRIP, validated 1-5 mm to step 25), touchdown() yardstick (clearance sd>4mm at bar-top height
  => grasp within ~50 steps in 16/16 recorded target cases). Train recorded clean-touchdown share: r0 0.70, r1 0.87-0.92.
## Candidates tested in predictor on 100 target starts (share clean touchdown r0 / r1)
- original: 0.24 / 0.49.  exact coordinate shift (min-norm IK): 0.22 / 0.44 (REFUTED for approach).  stretch variants: no better.
- post-clip shoulder x0.5: 0.55 / 0.76 ; vertical-only x0.5: 0.51 / 0.69 (idealised, not weight edits).
- Subtracting a class-mean direction of h1 from shoulder rows of W2 (d = early(t3-12) minus close(t33-41), lift&hold projected out; mref = close mean):
  gamma = median early pre-clip - level. level 0.46: 0.53 / 0.69 ; level 0.0 (gamma 3.26 / 2.26): 0.70 / 0.76, no deadlock, acts as a DELAY
  (gripper rises ~5 cm then descends, touchdown step ~36 / 27). Side effect: hold shoulder command +0.2 rms noise.
- Dead ends: single h1 units (none clean), velocity feedback (unstable), uniform shoulder row scaling (kills lift), shoulder-free IK (singular).
## Plan
- Component A (approach): direction-based delay of shoulder descent in W2 rows 1, 9 (+ b2).
- Component B (heights): input re-reading in b0/W0 so lift height (and maybe grasp height) is referenced 2.8 cm higher. Need: what hold regulation reads.
"""
open('/work/notes.md', 'w').write(notes)

def hold_sens(obs_h, label):
    i0b, i1b, g0b, g1b = intended(W_orig, obs_h)
    print(f'{label}: baseline intended vertical offset r0 {np.median(i0b[..., 2])*1000:+.1f} mm, r1 {np.median(i1b[..., 2])*1000:+.1f} mm; grip cmds {np.median(g0b):+.2f} {np.median(g1b):+.2f}')
    def rep(name, o):
        i0, i1, g0, g1 = intended(W_orig, o)
        print(f'   {name:46s}: d vertical r0 {np.median((i0 - i0b)[..., 2])*1000:+6.1f} mm, r1 {np.median((i1 - i1b)[..., 2])*1000:+6.1f} mm | grip r0 {np.median(g0):+.2f} (share>0 {(g0 > 0).mean():.2f}), r1 {np.median(g1):+.2f} ({(g1 > 0).mean():.2f})')
    d = 0.028
    o = obs_h.copy(); o[..., 9] -= d; o[..., 12] -= d; rep('handle z -2.8cm only', o)
    o = obs_h.copy(); o[..., 2] -= d; rep('pot z -2.8cm only', o)
    o = obs_h.copy(); o[..., 9] -= d; o[..., 12] -= d; o[..., 2] -= 0.014; rep('handles -2.8, pot -1.4 (pot-side shift)', o)
    o = obs_h.copy(); o[..., 15] -= d; o[..., 18] -= d; rep('g2h z -2.8cm only', o)
    o = move_robot(move_robot(obs_h, 0, np.array([0, 0, -d])), 1, np.array([0, 0, -d])); rep('robots perceived 2.8cm lower (joints,eef,g2h)', o)
    o2 = o.copy(); o2[..., 15] = obs_h[..., 15]; o2[..., 18] = obs_h[..., 18]; rep('robots lower, g2h kept', o2)
    o3 = o2.copy(); o3[..., 9] -= d; o3[..., 12] -= d; o3[..., 2] -= 0.014; rep('full shift: robots + handles + pot, g2h kept', o3)
    o = obs_h.copy()
    for r in (0, 1):
        full = move_robot(obs_h, r, np.array([0, 0, -d]))
        for k in ('joint_pos', 'joint_pos_cos', 'joint_pos_sin'): o[..., F[f'robot{r}_{k}']] = full[..., F[f'robot{r}_{k}']]
    rep('joint angles only (2.8cm lower)', o)
hold_sens(obs_tr[tr_s][::3, 300::20], 'TRAIN hold states')
hold_sens(obs_tg[succ_i][:, 300::10], 'TARGET hold states (successes)')
```