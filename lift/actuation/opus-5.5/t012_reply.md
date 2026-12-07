HYPOTHESIS: A 2-step (100 ms) delay on all 8 action channels makes the reactive policy act on stale state; feeding the first layer a constant-velocity extrapolation of the observation about 0.1 s ahead (a Smith-predictor-style look-ahead) should restore the timing the policy was trained for.

The kinematic data models fit well: gripper_to_cube_pos = cube_pos - eef_pos exactly. Linear maps from 2-step joint displacement to 2-step changes in eef_pos, eef_quat and eef_quat_site explain R² 0.93-0.9995 of the variance. sin(q) and cos(q) vary only modestly over the task (largest std about 0.1, on joints 1 and 3), so a fixed linearisation point (the data mean) is acceptable for the cos/sin channels. Now I'll build the look-ahead as a linear map on the raw observation, ô = o + M·o, where M uses only the velocity fields (joint_vel, gripper_qvel) with horizon τ = 0.1 s, the physical delay, not a tuned value. I'll check how well ô[t] predicts the recorded o[t+2] in the target data, field by field, against the "no prediction" baseline (o[t] as the estimate of o[t+2]). I'll also measure the lift-phase eef speed, to judge whether treating the cube as static (the predicted gripper_to_cube changes while the cube is held) is a problem.

```python
CLIP = float(NORM['clip_obs']); EPS=float(NORM['epsilon'])
mu = NORM['obs_mean'].astype(np.float64); s = np.sqrt(NORM['obs_var'].astype(np.float64)+EPS)
print('clip_obs', CLIP, 'frac clipped target', (np.abs((obs_tg-mu)/s)>CLIP).mean(0).round(3).max(), 'train', (np.abs((obs_tr-mu)/s)>CLIP).mean().round(5))
F = OBS_FIELDS
Jeef,_ = kin_fit(F['eef_pos'],[tr,tg]); Jq,_ = kin_fit(F['eef_quat'],[tr,tg]); Jqs,_ = kin_fit(F['eef_quat_site'],[tr,tg])
qall = np.concatenate([obs_tr[:,10:17], obs_tg[:,10:17]])
sbar = np.sin(qall).mean(0); cbar = np.cos(qall).mean(0)

def build_M(tau=0.1, cube_follow=False, fields=('q','cs','eef','g2c','quat','grip')):
    M = np.zeros((60,60))
    v = np.arange(31,38)
    for j in range(7):
        if 'q' in fields: M[10+j, v[j]] = tau
        if 'cs' in fields:
            M[17+j, v[j]] = -sbar[j]*tau
            M[24+j, v[j]] = cbar[j]*tau
    if 'eef' in fields: M[45:48, v] = tau*Jeef.T
    if 'g2c' in fields: M[7:10, v] = -tau*Jeef.T
    if 'quat' in fields:
        M[48:52, v] = tau*Jq.T; M[52:56, v] = tau*Jqs.T
    if 'grip' in fields:
        M[56,58] = tau; M[57,59] = tau
    return M

def pred_quality(M, d):
    ob = d['obs']; P = ob[:,:-2] + ob[:,:-2]@M.T; Tt = ob[:,2:]; B = ob[:,:-2]
    res={}
    for nm,sl in F.items():
        e_p = ((P[...,sl]-Tt[...,sl])**2).sum(); e_b=((B[...,sl]-Tt[...,sl])**2).sum()
        res[nm]=round(1-e_p/max(e_b,1e-12),3)
    return res
M1 = build_M(0.1)
print('target: fraction of 2-step change explained by prediction', pred_quality(M1, tg))
print('train : fraction explained', pred_quality(M1, tr))
# eef speed by phase in target
for d,nm in [(tr,'train'),(tg,'target')]:
    ob=d['obs']; ev=np.linalg.norm(ob[:,2:,45:48]-ob[:,:-2,45:48],axis=-1)
    z=ob[:,:-2,2]; grasped = z>0.83
    print(nm,'mean |d2 eef| (m) not lifted', ev[~grasped].mean().round(4), ' lifted', ev[grasped].mean().round(4))
```