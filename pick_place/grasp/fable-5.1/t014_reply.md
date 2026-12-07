HYPOTHESIS: the target gripper actuates ~3x more slowly (finger ramp 0.0207 vs ~0.06 m/s) while the policy's arm timing is set by arm/carton configuration, so the arm carries off before the fingers close and drifts past the drop point before they open; target successes are the lucky cases where chattering had pre-closed the fingers or the carton slid along without toppling.

The two successes confirm the mechanism: in seed 15 the chattering command had already half-closed the fingers (gq 0.029) during a vertical descent so closure took only 6 steps; in seed 1 the carton was dragged 5 cm by half-closed fingers and happened not to topple. The most principled fix candidate is a time dilation of the arm (scale arm output rows by s≈1/3, and rescale the velocity-type inputs by 1/s so the network perceives training-like velocities), which makes the gripper as fast *relative to the arm* as in training; its risks are output saturation (non-uniform slowdown), the policy's reliance on velocity inputs, and the 500-step budget. I now check (a) whether joint 6 (always saturated) is actually moving or pinned at a limit, (b) how joint_acc behaves (to decide how to rescale it), and (c) the time budget: the distribution of training place times vs 500·s.

```python
jp = tr['obs'][:,:,14:21]; jv = tr['obs'][:,:,35:42]; ja = tr['obs'][:,:,42:49]
print('joint 6 pos range', jp[:,:,6].min().round(3), jp[:,:,6].max().round(3), ' |vel| median', np.median(np.abs(jv[:,:,6])).round(3), ' 90pct', np.percentile(np.abs(jv[:,:,6]),90).round(3))
print('other joints |vel| median', np.median(np.abs(jv),axis=(0,1)).round(3), ' 90pct', np.percentile(np.abs(jv),90,axis=(0,1)).round(3))
print('joint_acc |.| median', np.median(np.abs(ja),axis=(0,1)).round(2), ' 90pct', np.percentile(np.abs(ja),90,axis=(0,1)).round(2))
# is joint_acc = diff(vel)/dt ?
d = (jv[:,1:,:]-jv[:,:-1,:])/0.05
print('corr(acc, dv/dt)', np.corrcoef(d.ravel(), ja[:,1:,:].ravel())[0,1].round(3), ' ratio median', np.median(ja[:,1:,:]/np.where(np.abs(d)>1e-6,d,np.nan)).round(3) if False else '')
print('acc vs dv/dt sample', ja[0,10:15,0].round(2), d[0,9:14,0].round(2))
# steady-state velocity per unit action: during carry, regress |v| on |a| for saturated steps
a_prev = tr['actions'][:,:-1,:7]; v_next = jv[:,1:,:]
m = np.abs(a_prev)>0.99
print('median |v| when |a|=1 (per joint):', [np.median(np.abs(v_next[:,:,j][m[:,:,j]])).round(3) for j in range(7)])
# time budget: training place times
pt = tr['phase_first_step'][:,4]; pt = pt[pt>=0]
for s in [0.33,0.4,0.5]:
    print(f's={s}: fraction of training place times exceeding 500*s={500*s:.0f}: {(pt>500*s).mean():.2f}')
print('NORM keys', list(NORM.keys()) if isinstance(NORM, dict) else type(NORM))
```