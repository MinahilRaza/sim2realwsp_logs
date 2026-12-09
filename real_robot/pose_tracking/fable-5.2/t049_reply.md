HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback has a loop gain well above 1 once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The edit is saved and the reloaded weights pass all four stated checks: they equal the tested candidate exactly, the static hold errors for the four goals are 0.033, 0.018, 0.009 and 0.008 m, the fast-band action reduction on the recorded oscillation is 3.4, 3.4, 5.6 and 5.7 on a2-a5, and the closed loops give 99 of 100 on the robot side (both arm variants) and 99 of 100 on the training side against 94 for the original. Only `W0` changed, in 74 of its 240 columns, and a copy is in `/work/best_1`. One part of the diagnosis is still an inference: I have attributed the instability to the robot's command path as a whole, without showing which of its features matters. Next I will run the original policy in the robot-side loop with one feature changed at a time (send every step, no look-ahead, short trajectory, and a training-like combination) and count oscillating rollouts. I will also predict the hold error of the saved policy for each of the 20 recorded target rollouts using their own recorded goal positions and gripper reading, and update the notes.

```python
with open('/work/notes.md', 'a') as f:
    f.write("""
## Runs 37-48  (EDIT SAVED in run 48; copy in /work/best_1)
- Training-side model v2 (2nd-order joint response fitted to e=q-ref driven by ref increments) reproduces recordings: 94/100, 98% same outcomes.
  Robot-side model stays pessimistic (oscillates more than robot, esp. proximal joints).
- Policy differences velocity across the 6 frames: e.g. wr1<-wr1 vel per-frame gains [-.09,.05,.09,.13,-.07,-.24], sum -.12, sum|.| .66;
  mean ratio 2.85. Alternative C = read each velocity input as mean over 6 frames: stops oscillation as well as scaling to 0.1.
  Margins (pessimistic robot loop): plain scaling quiet up to 0.2, fails 0.25; averaging quiet at x1, marginal x1.5, fails x2.
- Comparison (train-side / robot-side ideal / play, successes of 100): original 94/5/6; scale0.1 95/96/82; joint-vel-only x0.1 95/7/16;
  tip-vel-only x0.1 94/56/53; average x1 95/96/86; route only 99/10/13; scale0.1+route 99/99/99; scale0+route 99/99/99; avg0.5+route 99/99/99.
- Settle time & reach fidelity: avg x0.5 + route settles 1.72 s (train) / 1.86 s (robot), dist-profile deviation from original max 0.12 m;
  scale 0.1/0 + route: 1.92-2.08 s, deviation up to 0.34-0.38 m. -> chose averaging x0.5.
- Sign control routing: -0.8 -> hold error p50 0.064; 0 -> 0.034; +0.8 -> 0.011.
- FINAL EDIT (F2), only W0: (1) for offsets 7..12 (arm_qd of 6 joints) and 20..22 (tip_vel): the 6 frame columns := 0.5 * mean of the 6
  original columns; (2) for each of 10 action-history slots l: col 150+9l+6 += 0.8*0.18*(W0[:,9]+W0[:,6])/10 ; col 150+9l+7 += 0.8*0.20*(W0[:,10]-W0[:,7])/10.
- Checks on saved weights: static hold error 4 goals 0.033/0.018/0.009/0.008; fast-band action reduction on recorded oscillation
  a2..a5 = 3.4/3.4/5.6/5.7 (plateau; weaker velocity does not raise it); internal action-history recursion not resonant (1.39 at period 10).
  Robot-side 100 goals 99/100 under all timing/noise/play/gate-off variations; shuffled starts 99; shifted goals 97; chain of 4 goals 4/4;
  20 recorded initial states 20/20; body off-nominal 99. Gripper observed open 0.3 rad breaks both original and edited (not in data).
""")
t0 = time.time()
print('Which feature of the robot command path destabilises the ORIGINAL policy? Robot-side loop, 100 goals: oscillating / success (ideal shoulder | sh1 play)')
paths = [('robot path (10 Hz, look-ahead 0.2, traj 0.2)', {}), ('send every step, rest unchanged', dict(send_every=1, dt_send=0.0219)), ('no look-ahead, rest unchanged', dict(look=0.0)),
         ('send every step + no look-ahead', dict(send_every=1, dt_send=0.0219, look=0.0)), ('send every step + no look-ahead + traj 0.04', dict(send_every=1, dt_send=0.0219, look=0.0, traj_D=0.04)),
         ('10 Hz, no look-ahead, traj 0.1', dict(look=0.0, traj_D=0.1)), ('10 Hz, look-ahead 0.1, traj 0.1', dict(look=0.1, traj_D=0.1))]
for lab, kw in paths:
    a = sim_target_batch(Wn, TGT_tr, Q0_tr, AH0_tr, **kw); b = sim_target_batch(Wn, TGT_tr, Q0_tr, AH0_tr, play=(0, 0.012, 0, 0, 0, 0), **kw)
    print(f'  {lab:46s} osc {(a["vmax"] > 0.2).sum():3d} succ {a["ok"].sum():3d} | osc {(b["vmax"] > 0.2).sum():3d} succ {b["ok"].sum():3d}')
print('time %.0f s' % (time.time() - t0))

print('\nPredicted static hold error of the SAVED policy for the 20 recorded target rollouts (own recorded goal position, body obs and gripper reading):')
pred = []
for k in range(20):
    n = min(LT[k], 400); seq = T['obs'][k, n-60:n].astype(float)
    tgt = seq[:, b5+14:b5+17].mean(0); f1x = seq[:, b5+6].mean(); base = seq[:, :12].mean(0); base[:6] = 0
    q0 = seq[:, b5:b5+6].mean(0) + DEFQ[:6]; a0 = T['actions'][k, n-60:n].mean(0).astype(float)
    e_o = np.linalg.norm(fixed_point(Wn, tgt, q0, a0, f1x=f1x, base=base)[2]); e_n = np.linalg.norm(fixed_point(Wsaved, tgt, q0, a0, f1x=f1x, base=base)[2]); pred.append((int(T['goal_id'][k]), e_o, e_n))
pred = np.array(pred)
for g in range(4):
    m = pred[:, 0] == g; print(f'  goal {g}: original {pred[m, 1].round(3)} -> saved {pred[m, 2].round(3)}')
```