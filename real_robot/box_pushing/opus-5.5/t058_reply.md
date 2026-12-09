HYPOTHESIS: The policy fails in the target mainly because the target controller caps each base velocity component at ±0.15 instead of the trained ±0.3. That distorts the policy's commanded direction and curvature and halves its speed. On top of this, the real Spot responds more slowly (lateral lag 0.5 s vs 0.14 s), and the arm-control stage adds a constant forward vx drift (≈ +0.010-0.012 m/s more than in training) that the policy cannot see. Fix A+B, saved, removes the distortion; a drift compensation (Fix C) is the next candidate.

The last run shows the extra forward drift is consistent across rollouts. vel_target at zero command has a median of +0.0134 m/s across rollouts (mostly 0.008-0.019) versus +0.0035 in training, and measured vx at zero command is +0.010 versus -0.003. It holds in all phases: near 0.0098, far 0.014, arm left or right, turning. So a constant output-bias compensation on vx is justified, with a matching b0 correction to keep the network's internal state identical. I am now writing the full readout and updated notes so that the next session can implement and check Fix C and then finish.

```python
readout = r"""
# READOUT (Spot push-box, target = real robot) — written after code run 57

## Setup facts (from /data)
- Policy MLP 46->512->256->128->8, ELU, action clip [-1,1]. a[0:3] base vel = 0.3*clip(a) (vx, vy, wz), a[3:8] arm targets = push+(0.6,0.6,0.8,0.8,0.6)*clip(a).
- obs slices: 0-2 base_lin_vel, 3-5 base_ang_vel, 6-8 proj grav, 9-13 arm_q_rel, 14-18 arm_qd, 19-21 ee_to_box(base frame), 22-30 box_rot(R_base^T R_box, row-major),
  31-33 goal_rel, 34-41 last_action (RAW unclipped previous output; verified obs[34:42]==prev raw), 42-43 (sin2e,cos2e), 44-45 (sin e, cos e).
- Files: /data/train_rollouts.npz (100 rollouts; 0-15 same start/goal as target), /data/target_rollouts.npz (16), /data/robot_logs/{push_debug,control_debug,terminal}_*.csv/log,
  sorted by name == target order. CSV rows == npz steps (lengths match). Column names e.g. 'raw[i]','obs[i]','act_vel[i]','cmd_vel[i]','wrapper_out.vel_target[i]',
  'wrapper_out.vel_smoothed[i]','sdk_sent_vel[i]','lin_vel_b[i]','ang_vel_b[i]','arm_q[i]','arm_target_abs[i]','wrapper_out.arm_ref[i]','box_pos[i]','box_quat_xyzw[i]','box_yaw',
  'robot_pos[i]','robot_quat_xyzw[i]','robot_yaw','odom_pos[i]','corner_max','goal_dist','yaw_err_deg','box_disp_xy[i]','base_height','wrapper_out.pose_target[i]'.
  Training arrays: vel_command, walk_cmd_vel, base_lin_vel_b, base_ang_vel_b, forearm_force, box_pose, robot_pose, corner_error, arm_q, arm_target_rel (rel. to stow), mid_out.
- Helper to load: P=[pd.read_csv(f) for f in sorted(glob('/data/robot_logs/push_debug_*.csv'))]; C likewise control_debug; arr(df,base,n)=stack of df[f'{base}[{i}]'].
- Outcomes: target 3/16 success<=60s (rollouts 4,7,14), but 15/16 succeed eventually (61-420 s). Train same starts 11/16; train all 72/100, median 18.9 s.

## Diagnosis (numbers)
1. VELOCITY CAP: target controller limits cmd_vel to +-0.15 per component (terminal: 'limit [0.15,0.15,0.15]'; cmd_vel max exactly 0.15). Trained range +-0.3.
   Policy saturates: |act_vel|>0.15 in 30-80% (vx), 70-97% (vy), 64-97% (wz) of target steps. Measured |v| target (0.09,0.13,0.135) vs train (0.148,0.257,0.260).
   Per-component capping distorts direction: mean 10.6 deg (p90 17.7) on target outputs, 9.5 on train outputs; orbit radius vy/wz changed >10% in 52% of orbit steps; vx/vy ratio x1.67 median.
2. LAG: fitted cmd->measured (dead d steps + 1st-order tau): TARGET vx d7 tau.148, vy d19 tau.124, wz d8 tau.027; TRAIN vx d3 tau.057, vy d1 tau.119, wz d0 tau.105.
   Effective: target .29/.50/.19 s vs train .12/.14/.11 s. Stages: cmd->vel_target lag 0, smoothing ~5 steps, SDK ~3 steps (sends ~9 Hz), Spot walking vy +15-17 steps.
   Under half-speed time scaling: training-equivalent lags vx .145 (train .12), vy .25 (.14), wz .095 (.105).
   Unsaturated gains ~1 (arm-control stage 0.97 both envs). No hard deadband (vx gain .5-.8 below 0.04 m/s).
3. FORWARD DRIFT (new, run 56-57): arm-control net output vel_target at zero vx command: target +0.0134 m/s (median over rollouts, range .008-.019, consistent near/far/arm/turn),
   train walk +0.0035. Measured vx at zero cmd: target +0.010, train -0.003. Regression |u|<0.14: target meas = 0.95u+0.0138, train 0.979u+0.002. => extra drift ~ +0.010..0.012 m/s.
   wz extra offset ~ +0.006 rad/s (small, skipped). vy offsets similar in both.
   At saturation: vx fwd gain 1.10, back 0.90 (target) vs 0.97/1.03 (train) = the +0.015 offset.
4. Policy is strongly self-latching via last_action (largest input sensitivity). Zeroing vel last_action collapses vy from -5..-8 to -0.4 (target 15, t=28-36 s).
   Box over-rotation in target: frac(e<-5deg) .287 vs .045 train; yaw-error sign changes 3.5 vs ~0-1. Latched segments ~2x longer in target (6.9 vs 3.3 s median).
5. Physical-only differences (network insensitive, no edit): body level (proj grav x .004 vs -.09 train; |da|~0.01), body ~8 cm lower (0.52 vs ~0.60 m; ee_to_box z at step 0: .197 vs .299;
   |da|<=.004 for z +0.1), pose_target zeroed in target, sh1 reaches rel .42 vs .54 (arm-control ref .28 abs vs ~.40 for clamped .45 cmd; |da|<=.011), el0 clamped ~1.15 abs in both,
   box tilt ~5 deg box-fixed (varies 1-7 deg, corr with box z -> partly physical; tilt-free box_rot |da| mean<=.024), mocap lag ~2 steps (.04 s).
   Forearm point at step 0 in base frame identical (0.66,0.0) -> no horizontal obs offset. During pushes the forearm point is ~4 cm closer to box (median .060 vs .097 m) on all faces.
   Body-box contact not the cause. Box rotates more per m in target (138 vs 103 deg/m).
6. Per-rollout distortion does not predict which target rollouts succeed (spearman ~0, n=16) -> distortion is a uniform handicap; outcomes hinge on contact events.
7. Ceiling under perfect 2x time scaling: train success within 30 s = 49% (all100), 38% (matched16) vs target now 19%.

## Edits
- Fix A (run 26 built WA=make_fixA(0.5); run 27 saved): W3[0:3]*=0.5, b3[0:3]*=0.5, W0[:,34:37]*=2. Exact: arm outputs identical, vel outputs exactly halved (given compensated feedback);
  executed = 0.15*clip(a_orig) -> direction error 0.00 deg, speed ratio 0.50 vs 0.56 orig.
- Fix B (run 31 make_fixAB): additionally W0[:,[0,1,5]]*=2 (velocity readings consistent with half-speed world). Target x2 medians (.185,.284,.272) ~ train (.139,.277,.267);
  noise x2 (.042,.035,.106) ~ train (.029,.033,.106). Never flips a base-output sign; mean |da|<=.03 every phase.
- SAVED NOW (run 47): Fix A+B in /work/edited and /work/best_2 (best_1 = A only). Verified: W0 cols [0,1,5,34,35,36], W3 rows 0-2, b3[0:3] changed only.
- Rejected alternatives: s=0.6 (dir err 2.95, speed .515), s=0.75 (6.4, .534), Z vx-only*0.5 (6.5, .533); Fix L latch weakening W0[:,35:37]*lam (.9/.8/.7): releases 0% of over-rotation
  pushes, flips 0.1-2% of vy decisions -> rejected; B alone ~ no effect on cap distortion.

## NEXT STEP (planned Fix C, drift compensation)
- b3[0] -= 0.04 (edited units: 0.3*0.04 = 0.012 m/s backwards) and b0 += 0.04*W0_edited[:,34] (= 0.08*W0_orig[:,34]) so the network sees the same internal last_action as original.
  Check exactness: with feedback a', edited output a'[0] = 0.5*a_orig[0] - 0.04, other outputs identical. Consider 0.035 (vt-based extra 0.010) vs 0.04 (measured 0.012).
  Note: compensation only acts while |a'|<0.5 (unsaturated vx, which is most vx steps: median |raw vx| 0.47 orig).
- Then save (W0,b0,W3,b3), copy to /work/best_3, update notes, FINAL ANSWER.
## Open questions
- vy lag (1.8x training-equivalent) not compensable linearly; physical contact differences (lower body/forearm) not addressable.
"""
open('/work/readout.md','w').write(readout)
open('/work/notes.md','a').write("""
- Forward drift (run 56-57): target arm-control vel_target vx offset at zero cmd +0.0134 (median over rollouts; consistent near/far/arm/turn) vs train +0.0035; measured +0.010 vs -0.003.
  Extra ~ +0.010-0.012 m/s. Planned Fix C: b3[0]-=0.04, b0+=0.04*W0_edited[:,34] (exact internal compensation).
- Per-rollout direction distortion doesn't predict success (spearman ~0) -> uniform handicap.
- Body ~8 cm lower on robot (0.52 vs ~0.60 m), forearm 10 cm lower rel. box at step 0; network insensitive.
""")
print(open('/work/notes.md').read()[-1500:])
```