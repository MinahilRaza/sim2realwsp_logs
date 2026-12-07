HYPOTHESIS: The policy uses robot0's finger velocity as its "fingers still travelling" signal, which keeps the hand in its approach motion during closing and releases the lift when the fingers stop; in the target environment robot0's gripper slews at half rate (the only change found), so this signal is half as strong, the hand starts lifting before the fingers have clamped handle0, and the grasp is missed or misplaced.

The direction analysis is not clean: the finger-travel signal's horizontal contribution has comparable components along and across my estimate of the handle bar (+17 ± 18 and -13.5 ± 15 mm/step), and the actual hand displacement during training closings is about 10 mm with a 10 mm spread in each horizontal direction. So I cannot claim the extra travel in target is purely along the bar; what I can say is that it is of the same size as the natural spread of grasp placements in training (std 23 mm horizontally, 8 mm vertically, with 86-95% success across the range), and that erring on the side of staying down at the handle is the benign direction compared with rising away from it. I will record the findings and the saved edit in the notes file now, and then do a last per-episode check of the edited policy on the six flipped target episodes at their first lift onset (states where the hand had not yet risen), comparing the commanded hand motion with the unedited policy.

```python
notes = """# NOTES (pot lift, target env repair)
## Diagnosis (runs 1-20)
- Target env difference: robot0's gripper set-point slews at HALF rate. Finger model (set-point c += speed*sign(a7), kp1000, damp100, F20)
  fits train r0/r1 and target r1 with speed 0.2 (rmse 0.04-0.08 mm); target r0 only with speed 0.1 (0.034 mm; 0.2 -> 3.8 mm). Arms, robot1 gripper, pot unchanged
  (hold commands equal in matched success pairs, run 35). Finger closing velocity: train ~0.064 m/s, target r0 ~0.034 m/s. Closing duration 9 -> 21 steps (median).
- Failure mechanism: robot0 arm lifts before fingers clamp handle0. Train: c0 at eef-rise = 1.0 in 20/20 twins; target: 0.1-0.9 in many.
  Missed/misplaced grasp (seeds 53,56,65,72,73,79) -> re-open/regrasp or slip -> drop. Seeds 11,14,68 fail in train too; 28 is hard in both.
- Localization: group patching (96 train eps): robot0_gripper_qvel waiting->lifting changes lift0 by -18.3 mm/step (robot0_joint_vel -17.5, gripper_qpos -3.9, rest <1).
  lift0 = 0.05*Jz0.a[0:7] (Jacobian rows fitted from data, R2 0.92-0.98).
- Finger-velocity signal = 'fingers travelling -> keep approach motion, do not lift' (affects x,y,z cmd of robot0 and weakly robot1). Distributed over many h0 units
  (top unit -1.5 of -14.9; additive) => edit input columns, not single units.
## Offline tests (runs 15-17, 21, 24, 28, 29)
- Frozen arrival states + synthetic fingers (96 train-episode states): ref (orig, train-rate fingers) r0 cmd (-31.3, 0.0, -9.5) mm/step, lift>5 in 15%;
  orig target-rate (-20.2, 5.0, +0.8), lift>5 in 42%; A x2 target-rate (-31.1,-0.8,-10.8), 15%, corr with ref 0.999; x1.5 dev 5.2/2.2/4.1; x2.5 4.1/3.1/5.3; x3 7.5/5.1/8.0 (V-shape, min at 2).
- Recorded target closing&hover states: lift0 -1.1 (37% >5) -> A2 -12.0 (10%); train reference -12.2 (8%). Stopped-on-handle states unchanged (+11.6).
- Side effects A2: still-finger states mean|da| 0.008-0.010; grip0 sign flips 0.45% target; hold states lift0 change <=0.2 for 90% of states (run 38).
- Alternative B (b2[7] += 1.0, close earlier): needs +1.0 for ~10 steps advance (5-26 spread), flips 13% of gripper decisions, kills re-open (4.8% -> 0.2%), gate unchanged. Rejected.
- Alternative A-units20 (only top-20 lift-gating units x2): restores dz (-10.5) but leaves dx deviation 8.4. Rejected.
- Grasp tolerance in training: handle offset at grasp dz -8.6..+20 mm (std 8), horizontal std 23 mm, success 86-95% across bins => extra travel during longer closing (~10 mm) tolerable.
## Current best edit (saved run 36, copy in /work/best_1)
- A2: W0[:,67:69] *= 2 ; b0 += W0_orig[:,c]*mu[c]/sd[c] for c in 67,68 (network reads 2*finger velocity of robot0).
"""
open('/work/notes.md','w').write(notes)
We=current_weights()
# per-episode check at first lift onset in flipped target episodes: first step in first closing where orig lift0>5 while fingers travelling and hand has risen <2 mm
for e in [13,14,15,17,18,19]:
    a,b=cs_tg[e],full0_tg[e]; zmin=np.minimum.accumulate(obs_tg[e,:,56])
    t0=None
    for t in range(a,b):
        if l0_tg[e,t]*1000>5 and (obs_tg[e,t,56]-obs_tg[e,a:t+1,56].min())<0.002 and abs(obs_tg[e,t,67])>0.015: t0=t; break
    if t0 is None: print('seed',seeds[e],'no onset found'); continue
    ts=np.arange(t0-2,t0+3)
    co=cart_cmd(raw_tg[e,ts])[0]; cn=cart_cmd(raw_out(We,obs_tg[e,ts]))[0]
    print(f"seed {seeds[e]} onset step {t0}: c0 {c0_tg[e,ts].round(1)} gap {((obs_tg[e,ts,65]-obs_tg[e,ts,66])*1000).round(0)} hand rise mm {((obs_tg[e,ts,56]-obs_tg[e,a:t0+1,56].min())*1000).round(1)}")
    print('    orig cmd z', co[:,2].round(0), ' edited cmd z', cn[:,2].round(0), '| orig cmd x', co[:,0].round(0),' edited cmd x', cn[:,0].round(0))
```