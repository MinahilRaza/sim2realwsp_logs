HYPOTHESIS: the policy reads the task phase/gripper timing from the joint-velocity pattern; the target's 2-step action delay and ~0.72× arm speed (lower stiffness) put the velocities out of the training range, so the policy closes the gripper 3–7 cm too high (toppling or corner-grasping the carton); rescaling the velocity inputs by 1/0.72 is the direct repair.

The mimicry test is the strongest evidence so far: applying the target's velocity scale (×0.72) to the training observations reproduces the target syndrome exactly — P(close) at d_z 0.10–0.13 rises from 0.28 to 0.82, the commit comes 5 steps earlier (10th percentile 25 steps) at d_z 0.082 instead of 0.055, with 38% of commits above 0.09 m — whereas mimicking the acceleration scale (×0.5) changes nothing. So the velocity reading is the cause and the acceleration channel is not; I keep Edit 1 (W0 velocity columns ×1.389) and leave acc untouched. I now check the one residual dynamics effect I have not quantified — lateral precision of the hand during the final descent (delay-induced), comparing the median lateral error in the 0.06–0.10 m height band before commit in both environments; if comparable, no further arm-control edit is warranted and I will finalise after updating the notes.

```python
def lateral_band(o,a,pf,n):
    vals=[]
    for e in range(n):
        c=first_commit(a[e]); c=c if c>0 else 200
        seg=o[e,30:c]; dz=seg[:,ep_pos][:,2]-seg[:,mp][:,2]; dxy=np.linalg.norm(seg[:,ep_pos][:,:2]-seg[:,mp][:,:2],axis=1)
        m=(dz>0.06)&(dz<0.10)
        if m.sum(): vals.append(np.median(dxy[m]))
    return np.round(np.median(vals),4), np.round(np.percentile(vals,[25,75]),4), len(vals)
print('median lateral error during final descent band before commit: train', lateral_band(tr['obs'],tr['actions'],tr['phase_first_step'],100), ' target', lateral_band(tg['obs'],tg['actions'],tg['phase_first_step'],20))
# lateral error at the moment the hand first reaches dz<0.07 (descent complete) regardless of commit
def lat_at_arrival(o,n):
    out=[]
    for e in range(n):
        dz=o[e,:,ep_pos][:,2]-o[e,:,mp][:,2]; k=np.where(dz[20:250]<0.07)[0]
        if len(k): t=20+k[0]; out.append(np.linalg.norm(o[e,t,ep_pos][:2]-o[e,t,mp][:2]))
    return np.round(np.median(out),4), len(out)
print('lateral error when hand first below dz 0.07: train', lat_at_arrival(tr['obs'],100), ' target', lat_at_arrival(tg['obs'],20))
with open('/work/notes.md','a') as f:
    f.write("""
## Confirmation (run 68): mimic target velocity scale on TRAIN states (vel x0.72): P(close) at dz .10-.13: 0.28->0.82, commit 5 steps earlier (p10 -25), dz 0.055->0.082, 38% commits dz>0.09 = target syndrome. acc x0.5 mimic: no effect. => velocity reading is the cause; acc left alone.
## Release rule: a7 release triggered by eef_quat_site (hand yaw) (swap +1.1/-1.9), training release x median 0.083 (p90 0.103, marginal). ep13 target fail = carton displaced 12cm during botched approach -> downstream of approach failure.
""")
```