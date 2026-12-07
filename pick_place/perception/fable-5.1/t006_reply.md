HYPOTHESIS: the target environment adds a constant bias of (+1.5, +1.5, 0) cm plus white noise (σ≈3 mm per axis) to the carton-position observation (milk_pos, and coherently milk_to_eef_pos), so the policy reaches for a point 2.1 cm away from the true carton and grasps late or misses.

The error between target and matched-training carton readings before contact is a remarkably constant bias (0.0150, 0.0149, −0.0002) m in every episode, independent of carton yaw, with zero-mean white noise of σ≈3 mm (lag-1 autocorrelation ≈ −0.05) and no drift. Since the quaternion jitter is bit-identical, the physics is unchanged — this is purely a sensing perturbation. Now I need to know (1) whether the perturbation persists after grasp (check milk_pos − eef_pos variability while the carton is held in target vs training), (2) how much the policy depends on the relative field (0–2) versus the absolute field (7–9), and (3) how the bias looks in the gripper frame during reach (to see whether a constant correction of the relative field is possible). I'll compute these from the data and with counterfactual forward passes on training observations (bias only, noise only).

```python
W = current_weights()
mean, var, eps, clipo = NORM['obs_mean'], NORM['obs_var'], NORM['epsilon'], NORM['clip_obs']
std = np.sqrt(var+eps)
print('std of fields 0-2,7-9:', std[0:3], std[7:10], 'mean', mean[0:3], mean[7:10], 'clip', clipo)
# (1) held-carton noise: milk_pos - eef_pos in world while grasp phase holds
ph_tr = tr['phases']; ph_tg = tg['phases']
def held_jitter(o, ph):
    out=[]
    for i in range(o.shape[0]):
        g = ph[i,:,1]  # grasp
        t = np.where(g)[0]
        if len(t)<30: continue
        d = o[i,t,7:10]-o[i,t,49:52]
        out.append(np.std(np.diff(d,axis=0),axis=0)/np.sqrt(2))
    return np.array(out)
print('held jitter train', held_jitter(tr['obs'],ph_tr).mean(0), 'target', held_jitter(tg['obs'],ph_tg).mean(0))
# (3) bias in gripper frame during reach (steps 20-80 train, all eps)
b = np.array([0.015,0.015,0.0])
gb=[]
for i in range(100):
    for t in range(20,80,5):
        Rm = R.from_quat(tr['obs'][i,t,52:56]).as_matrix()
        gb.append(Rm.T@b)
gb=np.array(gb); print('gripper-frame bias mean', gb.mean(0), 'std', gb.std(0))
# gripper z-axis direction in world (pointing down?)
zax=[]
for i in range(100):
    for t in range(20,120,10):
        zax.append(R.from_quat(tr['obs'][i,t,52:56]).as_matrix()[:,2])
zax=np.array(zax); print('eef z axis mean', zax.mean(0), 'std', zax.std(0))
```