HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs (joint velocities and fingertip velocity, plus the rattling gripper velocity f1x qd). Their high-frequency loop gain is too large for the robot's command path (`predict(0.2)` passing ~80% of the filtered target directly, sampled at ~9.2 Hz near the policy's natural 5 Hz dither).

The checks mostly came out as predicted:
- Reactivity: at the robot's hold states, the deviation of the command from the policy's static intent halved for every joint (ratio 0.39–0.52; wr1 0.234 → 0.112 rad). Training shows the same ratio (~0.48).
- Approach: changes are moderate (mean max-joint 0.10 rad in training "far"). Earlier projections showed no push toward overshoot.
- Body outputs: they change by only 0.02–0.07.
- Calm training states: the commanded fingertip moves 0.53 cm per step on average (p90 0.95 cm).

That calm-state number may be mostly reduced reaction to velocity noise, i.e. less dither, rather than a shifted hold point. That distinction matters because training holds sit at d ≈ 0.033 m (p95 0.046 m) against a 0.05 m limit. So I will average the commanded fingertip over the last 2 s of each training rollout and compare edited versus original: the norm of the mean shift and its component along the goal direction. A time-averaged shift well below 0.5 cm, not pointing away from the goal, means the hold point is preserved.

```python
shifts=[]; along=[]; dist_now=[]
for e in range(100):
    if tr['end_reason'][e]!='time_out': continue
    o=tr['obs'][e,300:400]; g=o[:,F['hist5_target_b']]
    p0=commanded_tip(W_orig,o).mean(0); p1=commanded_tip(Wc,o).mean(0)
    tip=(g-o[:,F['hist5_err5']]/5).mean(0); u=(g[0]-p0)/max(np.linalg.norm(g[0]-p0),1e-6)
    shifts.append(np.linalg.norm(p1-p0)); along.append(np.dot(p1-p0,u)); dist_now.append(np.linalg.norm(g[0]-p0))
shifts=np.array(shifts); along=np.array(along); dist_now=np.array(dist_now)
print('time-averaged commanded-tip shift over last 2 s (cm): mean %.2f p90 %.2f max %.2f'%(shifts.mean()*100,np.percentile(shifts,90)*100,shifts.max()*100))
print('component toward goal (cm): mean %+.2f p10 %+.2f p90 %+.2f'%(along.mean()*100,np.percentile(along,10)*100,np.percentile(along,90)*100))
print('orig commanded-tip-to-goal dist (cm) mean %.2f; edited %.2f'%(dist_now.mean()*100, np.mean([np.linalg.norm(tr['obs'][e,399,F['hist5_target_b']]-commanded_tip(Wc,tr['obs'][e,300:400]).mean(0)) for e in range(100) if tr['end_reason'][e]=='time_out'])*100))
```