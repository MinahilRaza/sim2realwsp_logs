HYPOTHESIS: the policy decodes the task phase (approach vs. holding/carrying) largely from the joint-velocity pattern; the target arm's ~0.72× speed makes its saturated approach velocities (≈0.11 rad/s) look like training's unsaturated holding/carry motions, so the gripper closes during the approach; reading velocities ×1/0.72 separates the phases again.

The swap attribution on the residual early-close states shows joint_vel is still the dominant positive driver (swapping in the training velocities changes pre7 by −3 to −3.6), with the half-closed finger state adding ≈−0.5 to −1.2 and acceleration ≈−1 in two cases; the target velocity vector there ([0.08,0.11,0.05,0.09,0.07,0.065,0.10]) has all joints moving at ≈0.1 rad/s, a signature that in training occurs during lifting/carrying rather than the final approach. I will now test the phase-confusion idea and the choice of scale: compare joint-speed norms per phase in both environments, and for scales 1.2–2.0 measure (a) the training commit shift/height, (b) the number of target episodes still committing at d_z>0.09 on recorded states, (c) release delay, (d) mean action change on training states. A scale that removes the high commits in the target while leaving the training commits in place is the one to save.

```python
sp_tr=np.linalg.norm(tr['obs'][...,jv],axis=-1); sp_tg=np.linalg.norm(tg['obs'][...,jv],axis=-1)
for p in range(5):
    print(f'{names_ph[p]:15s} joint speed norm median train {np.median(sp_tr[lab_tr==p]):.3f}  target {np.median(sp_tg[lab_tg==p]):.3f}')
def eval_scale(vs):
    W_=scaled_W(vs,1.0)
    rows=commit_table(tr['obs'],tr['actions'],tr['phase_first_step'],W_,range(100))
    d=np.array([(r[3]-r[1]) for r in rows if r[1]>=0 and r[3]>=0]); dz1=np.array([r[4] for r in rows if r[3]>=0])
    rt=commit_table(tg['obs'],tg['actions'],tg['phase_first_step'],W_,range(20))
    hi=[r[0] for r in rt if r[3]>=0 and r[4]>0.09]; none=[r[0] for r in rt if r[3]<0]
    A_tr=policy_act(W_,tr['obs'][:,20:250].reshape(-1,64)); A0=policy_act(W,tr['obs'][:,20:250].reshape(-1,64))
    p7=pre7(tg['obs'],W_)
    # release delay in training
    rd=[]
    for e in range(100):
        tc=tr['phase_first_step'][e,3]
        if tc<0: continue
        rec=np.where(tr['actions'][e,tc:,7]<0)[0]; new=np.where(pre7(tr['obs'][e,tc:],W_)<0)[0]
        if len(rec) and len(new): rd.append(new[0]-rec[0])
    print(f'scale {vs}: train commit shift median {np.median(d):.0f} p90 {np.percentile(d,90):.0f}, dz median {np.median(dz1):.3f}, frac dz>0.09 {np.mean(dz1>0.09):.2f} | target high commits {hi} none {none} | train release delay median {np.median(rd):.0f} max {max(rd)} | mean|da| joints {np.abs(A_tr[:,:7]-A0[:,:7]).mean():.3f} grip {np.abs(A_tr[:,7]-A0[:,7]).mean():.3f}')
for vs in [1.0,1.2,1.39,1.6,1.8,2.0]: eval_scale(vs)
```