HYPOTHESIS: the policy times its gripper from the joint-velocity profile; the target arm's 2-step delay and ~0.72× speed make the slow descent read as "arrival", so the gripper closes too high/off-centre (toppling or corner-grasping the carton); reading velocities on the training scale (W0 velocity columns ×1/0.72) should restore the timing, but the residual early closes (ep 10, 15) suggest a second input channel is also mis-read.

In ep 10 and 15 the target hand first centres laterally while staying at d_z≈0.13 (training is already centred by step 40 and descending), and only then begins its descent; the policy's close pre-activation spikes to +1.5/+2.3 (edited: +0.6/+1.4) a few steps into that descent at d_z≈0.12, where the matched training states give a7 ≈ −0.25…+0.4 (no commit). To find which input makes the difference in these residual cases, I will repeat the group-swap attribution between these target states and training states at similar height and descent speed (train ep 15 step 49/52, train ep 10 step 43/46), with and without the velocity rescale. If the residual positive pre7 is carried by the acceleration or gripper-state inputs, I will consider a complementary edit on that pathway; if it is carried by velocities that the rescale only partially corrects, a slightly larger rescale may be justified.

```python
def swap_attr(xt,xr,W_):
    def p(x):
        h0=np.tanh(x@W_['W0'].T+W_['b0']); h1=np.tanh(h0@W_['W1'].T+W_['b1']); return (h1@W_['W2'].T+W_['b2'])[7]
    pt=p(xt); pr=p(xr); out={}
    for g in groups:
        xs=xt.copy(); xs[OBS_FIELDS[g]]=xr[OBS_FIELDS[g]]; out[g]=p(xs)-pt
    return pt,pr,out
pairs=[(15,58,15,49),(15,56,15,52),(10,62,10,43),(10,60,10,46)]
for Wname,W_ in [('orig',W),('vel1.39',cands2['vel1.39'])]:
    print('=====',Wname)
    for et,tt,er,trr in pairs:
        xt=normalize(tg['obs'][et,tt]); xr=normalize(tr['obs'][er,trr]); pt,pr,out=swap_attr(xt,xr,W_)
        print(f'tgt ep{et} t{tt} pre7 {pt:+.2f} vs trn ep{er} t{trr} pre7 {pr:+.2f} | swap effects:', ' '.join(f'{g[:7]}:{v:+.2f}' for g,v in out.items() if abs(v)>0.25))
# raw values of the biggest groups for the ep 15 pair: joint_vel, joint_acc, gripper
et,tt,er,trr=15,58,15,49
print('tgt joint_vel', np.round(tg['obs'][et,tt,jv],3)); print('trn joint_vel', np.round(tr['obs'][er,trr,jv],3))
print('tgt joint_acc', np.round(tg['obs'][et,tt,ja],2)); print('trn joint_acc', np.round(tr['obs'][er,trr,ja],2))
print('acc norm std', np.round(np.sqrt(NORM['obs_var'][ja]),2))
print('tgt gripper qpos/qvel', np.round(tg['obs'][et,tt,60:64],4), ' trn', np.round(tr['obs'][er,trr,60:64],4))
```