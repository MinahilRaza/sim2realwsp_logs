HYPOTHESIS: Two causes: (1) the policy's velocity feedback (joint target shifts of up to 0.45 rad per rad/s) has a loop gain well above 1 at the oscillation frequency once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

Over 100 goals and start poses the picture holds. In the pessimistic robot-side loop the original policy succeeds in 5-6 of 100 with 93-95 still oscillating, in line with the recorded 0 of 20. Velocity scaling alone stops every oscillation but succeeds in 96 (ideal shoulder) or 82 (with shoulder play), the failures all being hold distances above 0.05 m. Adding the body routing gives 99 of 100 in both arm variants, a median final distance of 0.014-0.015 m, and 79-87 rollouts latched by the hold gate; velocity scale 0 performs the same as 0.1, and 0.25 leaves 3 oscillating with the ideal shoulder. These counts come from a model that oscillates more readily than the robot, so I read them as evidence of stability and of reach coverage, not as a success forecast. Next I will vary the conditions the task says may change: longer dead time, different send interval, trajectory duration and look-ahead, slower loop, observation noise at and above the training level, and larger shoulder play, for the two leading candidates. I will also record the progress in the notes.

```python
with open('/work/notes.md', 'a') as f:
    f.write("""
## Runs 27-36
- Arm response: 2nd-order tracking lag does not improve the replay fit. Hold phase: sh1 follows fast sent changes with slope 0.36
  (others 0.92-1.13); reach phase all ~1.0. Modelled as play 0.012 rad on sh1 (variant 'play'); 'ideal' = no play.
- Offline closed loops (robot-side: exact wrapper code + fitted cubic arm; training-side: filter, 2-step delay, 500 Hz ref, 1st-order
  joint lag) are BOTH too oscillatory vs recordings (training model 38/100 vs 94 recorded) -> use only as PESSIMISTIC tests.
- Linearisation at hold points: position loop eig |.| <= 0.76 (contraction). Velocity gain d(target)/d(qd) up to 0.45 s (wr1 row),
  0.15-0.29 s (el0 row) -> gain 4-13 at 4.6 Hz. Action-history self gain eig <= 0.84.
- Candidate A: scale W0 columns of arm_qd (6 joints) + tip_vel, all 6 frames (VEL_COLS) by s. Pessimistic robot loop, 4 goals:
  s=0.5 still oscillates, 0.25 marginal (goal 0), 0.1 and 0 fully quiet. Hold point unchanged (static offsets remain).
- Candidate for offset: edit_body_route(kappa): W0[:, acthist a6 cols] += kappa*0.18*(W0[:,9]+W0[:,6])/10,
  W0[:, acthist a7 cols] += kappa*0.20*(W0[:,10]-W0[:,7])/10 (all 10 lags). Static hold error over 99 goals: original p50 0.034
  (9 below 0.02); kappa 0.65-1.0: p50 0.011-0.014, 98 < 0.05, ~70 < 0.02; flat in kappa. err5 x3: p50 0.016 but goal 0 0.051 and one
  goal jumps 0.9 m -> rejected. Internal loop gain of routing: +0.1 pitch, +0.05 roll.
- Combined (vel x0.1 + route 0.8), pessimistic robot loop: 4 goals all OK (g0 0.024-0.029, g1-3 0.006-0.020, gate latches);
  100 training goals/start poses: 99/100 both arm variants (original 5-6/100; vel x0.1 alone 96 / 82; vel x0 + route 99; x0.25 96-99).
- Current best candidate: edit_combo(s_vel=0.1, kappa=0.8). NOT YET SAVED.
""")

def cond_test(Wv, name):
    conds = [('nominal', {}), ('dead x2', dict(dead=2*DEAD)), ('dead +0.04 s', dict(dead=DEAD + 0.04)), ('send every 3', dict(send_every=3)), ('send every 8', dict(send_every=8)),
             ('traj 0.1 s', dict(traj_D=0.1)), ('traj 0.35 s', dict(traj_D=0.35)), ('look-ahead 0', dict(look=0.0)), ('look-ahead 0.35', dict(look=0.35)),
             ('loop 30 ms', dict(dt_norm=0.030, dt_send=0.040)), ('noise train', dict(noise=(0.005, 0.05))), ('noise 3x', dict(noise=(0.015, 0.15))),
             ('play sh1 0.03', dict(play=(0, 0.03, 0, 0, 0, 0))), ('play all 0.01', dict(play=(0.01,)*6)), ('gate off', dict(gate_on=False)),
             ('gate off + noise', dict(gate_on=False, noise=(0.005, 0.05)))]
    for cn, kw in conds:
        r = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr, **kw)
        print(f'  {cn:18s} success {r["ok"].sum():3d}/100 | dist p50 {np.median(r["dfin"]):.3f} p90 {np.percentile(r["dfin"], 90):.3f} | oscillating {(r["vmax"] > 0.2).sum():3d} | dist>0.05 {(r["dmax"] > 0.05).sum():3d} | latched {r["latched"].sum():3d}')
t0 = time.time()
for name, Wv in [('vel x0.1 + route 0.8', edit_combo(Wn, 0.1, 0.8)), ('vel x0 + route 0.8', edit_combo(Wn, 0.0, 0.8))]:
    print(name); cond_test(Wv, name)
print('time %.0f s' % (time.time() - t0))
```