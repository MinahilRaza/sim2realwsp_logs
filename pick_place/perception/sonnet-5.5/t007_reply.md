HYPOTHESIS: Only the carton position observation is corrupted. The target reports the carton at true + (+1.49, +1.50, 0) cm (world frame) + about 3 mm white noise, in both milk_pos and milk_to_eef_pos. The real carton is where training had it, so the policy reaches and grasps about 2.1 cm off the real carton.

The ground-truth reach flag agrees with distances from the de-biased carton position at 97.8% of pre-grasp steps (79 disagreements, mostly noise near the 5 cm threshold). With the raw observed position it agrees at only 92.4% (268 disagreements). So the carton is physically unmoved and only its reported position is shifted. Undoing the bias for milk_pos is easy in b0, because it is a constant offset in normalised input space. milk_to_eef_pos, however, carries the bias rotated into the gripper frame, R^T b, which depends on gripper yaw. Next I'll check how much the gripper orientation varies during reach and grasp in the training rollouts, and how strongly the network's first layer reads each of the two position fields, given the normalisation scales. These two facts decide whether a constant correction of the milk_to_eef input is accurate enough, or whether I need an orientation-dependent fix.

```python
mean = NORM['obs_mean']; var = NORM['obs_var']; eps=NORM['epsilon']; sd = np.sqrt(var+eps)
print('clip_obs', NORM['clip_obs'])
for k in ['milk_to_eef_pos','milk_pos','eef_pos','eef_quat','milk_quat']:
    s=F[k]; print(k, 'mean', mean[s].round(4), 'sd', sd[s].round(4))
W0 = load_original('W0')
for k in ['milk_to_eef_pos','milk_pos','eef_pos']:
    s=F[k]; print(k, 'col norms W0', np.linalg.norm(W0[:,s],axis=0).round(2), 'per-metre', (np.linalg.norm(W0[:,s],axis=0)/sd[s]).round(1))
# gripper yaw during train episodes: compute world-frame yaw of gripper x axis
def yaw(o):
    R = Rot.from_quat(o[..., F['eef_quat']].reshape(-1,4))
    xax = R.apply(np.array([1,0,0]))
    zax = R.apply(np.array([0,0,1]))
    return np.arctan2(xax[:,1],xax[:,0]).reshape(o.shape[:-1]), zax.reshape(o.shape[:-1]+(3,))
ya, za = yaw(tr['obs'])
print('home yaw', np.degrees(ya[:5,0]).round(1), 'z axis', za[0,0].round(3))
fg = tr['phase_first_step'][:,1]
yg = np.array([ya[e,fg[e]] for e in range(100) if fg[e]>0])
print('yaw at grasp onset (deg) percentiles', np.percentile(np.degrees(yg),[0,10,50,90,100]).round(1))
print('yaw over steps 0..fg spread per episode (deg) median', np.median([np.degrees(ya[e,:fg[e]].max()-ya[e,:fg[e]].min()) for e in range(100) if fg[e]>0]).round(1))
print('z axis at grasp', np.array([za[e,fg[e]] for e in range(100) if fg[e]>0]).mean(0).round(3))
```