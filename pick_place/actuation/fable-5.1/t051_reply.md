HYPOTHESIS: the policy's gripper decision is driven mainly by the joint-velocity pattern (it uses the arm's speed profile as a phase clock: full descent speed ≈0.16 rad/s → stay open, slowing → close); in the target the slower, delayed arm never exceeds ≈0.11 rad/s, which the policy reads as "already slowing down near the carton", so it closes 4–7 cm too high.

The group-swap attribution is decisive: substituting the joint velocities alone changes the gripper pre-activation by up to ±7 (mean |effect| ≈1.3–1.8), while the relative carton position contributes only +0.1 to +1.0 and all other groups ≈0; so the premature close in the target is caused by what the policy reads from joint_vel, not by where the hand actually is. The natural mechanistic repair is to make the policy read velocities (and possibly accelerations) on the training scale, i.e. multiply the joint_vel columns of W0 by ≈1/0.72. I will first measure the actual velocity/acceleration scale ratios between environments during the saturated transit phase, then test the counterfactual on all target approach states: with the velocity columns rescaled, P(close) as a function of height should drop at d_z > 0.08 (training-like) while the training-set actions should change little. If rescaling velocity does not restore the training-like close curve, the hypothesis is wrong or incomplete.

```python
# scale ratios: std of joint_vel / joint_acc during steps 5-60 (transit, mostly saturated commands) per joint
sv_tr=tr['obs'][:,5:60,jv].std(axis=(0,1)); sv_tg=tg['obs'][:,5:60,jv].std(axis=(0,1))
ja=OBS_FIELDS['joint_acc']; sa_tr=tr['obs'][:,5:60,ja].std(axis=(0,1)); sa_tg=tg['obs'][:,5:60,ja].std(axis=(0,1))
print('vel std ratio tg/tr per joint', np.round(sv_tg/sv_tr,2), ' acc std ratio', np.round(sa_tg/sa_tr,2))
print('vel |mean| ratio', np.round(np.abs(tg['obs'][:,5:60,jv]).mean((0,1))/np.abs(tr['obs'][:,5:60,jv]).mean((0,1)),2))
print('norm mean/std of joint_vel', np.round(NORM['obs_mean'][jv],3), np.round(np.sqrt(NORM['obs_var'][jv]),3)) if isinstance(NORM,dict) else print(type(NORM))
def scaled_W(vs=1.0, as_=1.0, b7=0.0):
    W_={k:v.copy() for k,v in W.items()}
    W_['W0'][:,jv]*=vs; W_['W0'][:,ja]*=as_; W_['b2'][7]+=b7; return W_
def close_curve(o,pf,W_):
    dz,dxy,vz=feats(o); p7=pre7(o,W_); m=approach_mask(o,pf)&(dxy<0.03); out=[]
    for lo,hi in [(0.03,0.06),(0.06,0.08),(0.08,0.10),(0.10,0.13),(0.13,0.2)]:
        s=m&(dz>=lo)&(dz<hi); out.append(np.mean(p7[s]>0) if s.sum()>0 else np.nan)
    return np.round(out,2)
print('P(close) by d_z bins [.03-.06, .06-.08, .08-.10, .10-.13, .13-.20]')
print('train orig ', close_curve(tr['obs'],tr['phase_first_step'],W))
for vs,as_ in [(1.0,1.0),(1.2,1.0),(1.39,1.0),(1.6,1.0),(1.39,1.39),(1.39,2.0),(1.0,2.0)]:
    W_=scaled_W(vs,as_)
    a_tr=policy_act(W_,tr['obs'][:,30:200].reshape(-1,64)); a0=policy_act(W,tr['obs'][:,30:200].reshape(-1,64))
    print(f'vel x{vs} acc x{as_}: target', close_curve(tg['obs'],tg['phase_first_step'],W_), ' train', close_curve(tr['obs'],tr['phase_first_step'],W_), ' mean|da| train joints', np.round(np.abs(a_tr[:,:7]-a0[:,:7]).mean(),3),'grip',np.round(np.abs(a_tr[:,7]-a0[:,7]).mean(),3))
```