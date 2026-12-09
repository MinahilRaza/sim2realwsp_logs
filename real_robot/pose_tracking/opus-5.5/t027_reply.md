HYPOTHESIS: The policy's velocity-feedback pathways (hist*_arm_qd and hist*_tip_vel inputs) give its near-goal loop too much gain at 4–6 Hz for the robot's command path. With the fitted plants, the loop eigenvalue at phase 0 is ≈1.13 at 4.9 Hz on the robot (unstable) versus ≈0.86 at 5.7 Hz in training. Both velocity pathways contribute about equally, while the action-history recursion is not the driver.

Pathway decomposition of the loop model:
- Halving only qd: 1.05 on the target.
- Halving only tip_vel: 0.90 on the target.
- Scaling both by 0.7: 0.81, about the training margin.
- Scaling both by 0.5: 0.59.
- Removing the action-history recursion entirely: still 1.03.

No low-frequency (0.3–1.5 Hz) crossing approaches 1 in any variant, so the slow settling dynamics are not endangered by velocity scaling. Before editing I will record these findings in /work/notes.md. I also need to check the other half of SUCCESS, the steady-state distance. In training the arm settles at d ≈ 0.04–0.049 m, very close to the 0.05 m limit, and goal 0 stops ~0.065 m short in both environments. So I will measure the final-second distance distribution over all training successes, and check whether the arm actions for goal 0 sit at the [−1, 1] clip (a geometry limit) or not (a policy steady-state offset).

```python
notes = """# WSP Spot arm reach: notes
## Environment difference (diagnosis, runs 1-26)
- Robot code: arm command sent only every 5th loop step (PUBLISH_FREQ 10 Hz, interval 0.109 s) as an SDK single-point trajectory,
  duration 0.2 s, to arm_ref_predict(0.2) = reference extrapolated 0.2 s toward the current filtered goal. No 0.04 s delay line.
  Loop period 21.8 ms mean (send steps ~30 ms). Training: 0.04 s delay, reference advanced at 500 Hz (tau 0.1, 1.2 rad/s, 8 rad/s^2), stiff PD.
- Step test (real arm): 0.2 s command: 50% at 0.128 s, 90% at 0.194 s; 0.1 s command: 50% at 0.077 s (dead time ~0.04-0.06 s).
- Hold gate identical in both (enter 0.02 m); never latches in target rollouts.
- Observations: no static offsets of note (pitch +0.008, f1x -0.01). Base noise smaller on robot.
## Failure mode
- Goals 1-3: reach near at same time as training (steps 37-61), then 4-5 Hz oscillation: tip speed 0.21-0.36 m/s mean after near
  (train 0.04); finite-diff confirms real motion. 65-76% of action-oscillation power on wr1 (~4.9 Hz), others ~4.2 Hz.
- Goal 0 (1.25,0,0.85): never within 0.05 in either env (dmin 0.064-0.075; train rollout 0 also fails).
- Training: policy already dithers at 5 Hz (wr1 action std 0.02-0.05) but accel limit (8 rad/s^2 -> <=0.008 rad at 5 Hz) caps it.
  On robot predict(0.2) passes the dither: sent wr1 alternates +-0.15 rad, joint +-0.08 rad.
- Frozen-arm test: action-history loop alone is stable (rings ~10-step period), so oscillation needs plant feedback.
## Loop analysis (linearized policy H via finite-diff Jacobians at hold states; ARX plant models fitted to data)
- Policy H (rad cmd / rad motion), wr1 diag: 0.8 @1Hz, 12.9 @5Hz (qd pathway 10.2); proximal joints dominated by tip_vel path at 5 Hz.
- Loop eig at phase 0: TARGET 1.13 @4.9 Hz (unstable, matches observed), TRAIN 0.86 @5.7 Hz.
- Scale qd & tip_vel paths: 0.7 -> TG 0.81 / TR 0.60 ; 0.5 -> TG 0.59 / TR 0.43. qd only 0.5 -> 1.05; tv only 0.5 -> 0.90; act-hist removal -> 1.03.
"""
open('/work/notes.md','w').write(notes)
# steady-state distance in training successes and goal 0 saturation
dl=[]
for e in range(100):
    if not tr['success'][e]: continue
    d,v=dist_speed(tr,e); dl.append(d[350:400].mean())
dl=np.array(dl); print('train successes: last-1s mean d percentiles', np.round(np.percentile(dl,[5,25,50,75,95]),3), 'max', dl.max().round(3))
print('fails:', [(e, tr['goal_id'][e], tr['end_reason'][e], round(dist_speed(tr,e)[0][-50:].mean(),3), round(dist_speed(tr,e)[1][-50:].max(),3)) for e in range(100) if not tr['success'][e]])
for D,name,es in [(tr,'TR',[0]),(tg,'TG',[0,4,8])]:
    for e in es:
        L=int(D['length'][e]); a=D['actions'][e,L-50:L]
        print(name,e,'goal0 last-50 mean arm action', np.round(a[:,:6].mean(0),2),' body',np.round(a[:,6:].mean(0),2), 'd',round(dist_speed(D,e)[0][-50:].mean(),3))
```