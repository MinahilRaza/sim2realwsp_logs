HYPOTHESIS: The target differs from training in the base velocity path in two ways: commands are clipped at ±0.15 instead of ±0.3, and the robot responds to them with a much longer delay (vy ≈ 0.45 s vs ≈ 0.11 s, yaw ≈ 0.17 s vs ≈ 0.08 s). So the robot moves slower and later than the policy expects.

Arm tracking looks the same in both environments: best lags of 11-17 steps for sh0/el0/el1/wr0 and similar spread. The constant offsets differ only because training targets are given relative to the stow pose, which I will check below. The base velocity response is clearly different. The best-correlation lag from command to measured velocity is 5-6 steps for vy and 3-5 for wz in training, but about 22 for vy and 8-9 for wz in the target. To see where that delay arises, I will follow a stretch of target data through each stage (cmd_vel → vel_target → vel_smoothed → sdk_sent_vel → measured) and estimate the lag of each stage. For training I will check vel_command → walk_cmd_vel → measured. I will also check the absolute sh1/el0 offsets in training (arm_q vs push pose + scaled action), to rule out an arm difference. If most of the delay sits in the smoothing/SDK stage or the real walking controller, it is a genuine environment change; the policy can only adapt to it by anticipating, e.g. by acting with less gain.

```python
def lag_of(a,b,maxl=60):
    a=a-a.mean(); b=b-b.mean()
    cs=[np.dot(a[:len(a)-l], b[l:])/np.sqrt(np.dot(a[:len(a)-l],a[:len(a)-l])*np.dot(b[l:],b[l:])+1e-12) for l in range(maxl)]
    return int(np.argmax(cs)), round(float(max(cs)),3)
for k in [0,5,8]:
    p=P[k]; c=C[k]
    cv=arr(c,'cmd_vel',3); vt=arr(c,'wrapper_out.vel_target',3); vs=arr(c,'wrapper_out.vel_smoothed',3); sv=arr(c,'sdk_sent_vel',3)
    lv=arr(c,'lin_vel_b',3); av=arr(c,'ang_vel_b',3); meas=np.c_[lv[:,0],lv[:,1],av[:,2]]
    print('target',k)
    for i,nm in enumerate(['vx','vy','wz']):
        print(nm,'cv->vt',lag_of(cv[:,i],vt[:,i]),'vt->vs',lag_of(vt[:,i],vs[:,i]),'vs->sv',lag_of(vs[:,i],sv[:,i]),'sv->meas',lag_of(sv[:,i],meas[:,i]),'cv->meas',lag_of(cv[:,i],meas[:,i]),
              'gain meas/cv', round(np.polyfit(cv[:-20,i], meas[20:,i],1)[0],2))
for k in [0,5,8]:
    n=int(tr['length'][k]); vc=tr['vel_command'][k,:n]; wc=tr['walk_cmd_vel'][k,:n]; meas=np.c_[tr['base_lin_vel_b'][k,:n,0],tr['base_lin_vel_b'][k,:n,1],tr['base_ang_vel_b'][k,:n,2]]
    print('train',k)
    for i,nm in enumerate(['vx','vy','wz']):
        print(nm,'vc->walk',lag_of(vc[:,i],wc[:,i]),'walk->meas',lag_of(wc[:,i],meas[:,i]),'vc->meas',lag_of(vc[:,i],meas[:,i]))
# absolute arm offset in training
k=5; n=int(tr['length'][k]); a=np.clip(tr['actions'][k,:n],-1,1); tgt_abs = push[:5]+a[:,3:8]*np.array([0.6,0.6,0.8,0.8,0.6])
q=tr['arm_q'][k,:n,:5]
print('train q - target_abs mean', (q[20:]-tgt_abs[:-20]).mean(0).round(3), 'target', (arr(C[5],'arm_q',7)[20:,:5]-arr(C[5],'arm_target_abs',6)[:-20,:5]).mean(0).round(3))
print('train arm_target_rel - tgt_abs (stow offset)', (tr['arm_target_rel'][k,:n,:5]-tgt_abs).mean(0).round(3), (tr['arm_target_rel'][k,:n,:5]-tgt_abs).std(0).round(3))
```