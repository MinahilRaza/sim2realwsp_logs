HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge); the lift itself is partly triggered by finger closing speed, so in some target episodes the reversal also comes late and the hand pushes into the carton.

No h1 unit switches at a consistent point of the descent: the best candidates (255, 155, 34) have switched in only 35-68% of episodes 18 steps before the reversal, so a descent-shaped offset cannot be built cleanly and the approach offset stays constant. A rough expected-failure estimate from the scan is flat between 0.7 and 1.0, so I will take a middle value near 0.8 and not tune it further. A different pattern in the matched table deserves a check before I finalise. In six target episodes the reversal came 4 or more steps later than in the matched training episode (seeds 3, 4, 5, 17, 21, 22) and five of those failed, against 5 failures in the 14 episodes with on-time reversals. If the slow finger speed fails to trigger the lift and the hand keeps descending into the carton, that is an arm-side consequence of the same cause, and the gripper-row edit alone would not remove it. I will look at the traces of seed 22 (reversal 5 steps late, never grasped, carton knocked over) in both environments to see what the hand does in those extra steps.

```python
def trace2(dd, phs, e, t0, t1, label):
    o = dd['obs'][e]; w = dd['width'][e]; P_ = dd['PRE'][e]
    q = o[:, 10:14]; tilt = np.degrees(np.arccos(np.clip(1 - 2*(q[:, 0]**2 + q[:, 1]**2), -1, 1)))
    print(label); print('   t  open  a7pre  eef_z  milk_z tilt  m2e_z  dxy(mm) qvel(mm/s)   a1    a3   jv1(rad/s) jv3  ph')
    for t in range(t0, t1):
        print(' %3d %5.1f %+6.2f  %.3f  %.3f %4.1f  %+4.0f   %4.0f   %+6.1f   %+5.2f %+5.2f  %+5.2f %+5.2f  %s'
              % (t, w[t], P_[t, 7], o[t, 51], o[t, 9], tilt[t], o[t, 2]*1000, np.linalg.norm(o[t, 49:51]-o[t, 7:9])*1000, o[t, 62]*1000, P_[t, 1], P_[t, 3], o[t, 36], o[t, 38], phs[e, t, :3].astype(int)))
e_tg = int(np.where(tgD['seed'] == 22)[0][0]); e_tr = int(np.where(trD['seed'] == 22)[0][0])
trace2(tgD, ztg['phases'], e_tg, 62, 96, 'TARGET seed 22 (reversal 80)')
trace2(trD, ztr['phases'], e_tr, 62, 84, 'TRAIN seed 22 (reversal 75)')
```