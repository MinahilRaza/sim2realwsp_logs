HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs (joint velocities and fingertip velocity, plus the rattling gripper velocity f1x qd). Their high-frequency loop gain is too large for the robot's command path (`predict(0.2)` passing ~80% of the filtered target directly, sampled at ~9.2 Hz near the policy's natural 5 Hz dither). Velocity read-out scaling (edit A) removes this.

The gain-margin view confirms robustness. Under all nine plant variants (gain ×0.7–1.4, 0–2 extra steps of delay), edit A keeps every loop eigenvalue at phase 0 below 1 (worst 0.84 at gain ×1.4). The original is unstable at nominal gain and above (1.10–1.58), and also in the mid band once delay is added. A second, independent risk remains for goals 2 and 3. Even in training the policy holds them at d ≈ 0.044–0.049 m, just inside the 0.05 m limit; the commanded fingertip itself sits ~3.5 cm from the goal on average. So without oscillation they would be near coin-flips. Next I will characterise this steady-state offset over all training successes:
- its direction (radial along the reach from the shoulder, vertical, lateral);
- whether it correlates with the policy's body commands at hold, which are never applied, i.e. whether the policy expects the body to close the remaining gap.

A consistent, body-related offset would be a second, environment-agnostic cause worth a targeted edit; a random offset would not.

```python
SH=np.array([0.292,0,0.188])
recs=[]
for e in range(100):
    if not tr['success'][e]: continue
    o=tr['obs'][e,350:400]; g=o[:,F['hist5_target_b']].mean(0); tip=(o[:,F['hist5_target_b']]-o[:,F['hist5_err5']]/5).mean(0)
    err=g-tip; r=(g-SH)/np.linalg.norm(g-SH)
    up=np.array([0,0,1.0]); lat=np.cross(up,r); lat/=np.linalg.norm(lat); upp=np.cross(r,lat)
    body=tr['actions'][e,350:400,6:].mean(0)
    recs.append([np.linalg.norm(err), err@r, err@upp, err@lat, np.linalg.norm(g-SH), g[2], *body])
R=np.array(recs)
print('n',len(R),'| err norm mean %.3f; radial (goal minus tip, + = tip short) mean %+.3f std %.3f; up-perp %+.3f std %.3f; lateral %+.3f std %.3f'%(R[:,0].mean(),R[:,1].mean(),R[:,1].std(),R[:,2].mean(),R[:,2].std(),R[:,3].mean(),R[:,3].std()))
print('body actions at hold mean', np.round(R[:,6:].mean(0),2), 'std', np.round(R[:,6:].std(0),2))
for j,nm in enumerate(['pitch','roll','height']):
    print(f'corr(body {nm}, radial err) {np.corrcoef(R[:,6+j],R[:,1])[0,1]:+.2f}, (up err) {np.corrcoef(R[:,6+j],R[:,2])[0,1]:+.2f}, (lat err) {np.corrcoef(R[:,6+j],R[:,3])[0,1]:+.2f}, (|err|) {np.corrcoef(R[:,6+j],R[:,0])[0,1]:+.2f}')
print('corr(|err|, shoulder-goal dist) %+.2f, (|err|, goal z) %+.2f'%(np.corrcoef(R[:,0],R[:,4])[0,1], np.corrcoef(R[:,0],R[:,5])[0,1]))
```