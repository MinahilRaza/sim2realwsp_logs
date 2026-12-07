HYPOTHESIS: the target environment multiplies the arm's controller stiffness by about 0.6 (kp ≈ 30 against 50, uniform across all 7 joints) and delays every action (arm and gripper) by 2 steps; the weaker arm yields under the handle's reaction load, and the delay turns the policy's velocity feedback into a ringing loop, so the posture drifts and the policy stalls on the less favourable door rotations.

The measurement is clean and uniform: the first-step response ratio is 0.625 for all joints (0.59-0.63), which implies kp ≈ 30 (27.7-29.9) for every joint, with the same action scale. So the environment is "delay 2 plus kp×0.6", not a joint-specific change. That points to a physically motivated edit pair: (1) raise the output gain on the seven arm rows by about 1/0.6 to restore the commanded torque (kp·0.05·a), and (2) scale the delayed dynamic channels (joint_vel, joint_acc, gripper_qvel) by about 1/g around zero, so their absolute feedback does not grow with the stronger output. I'll evaluate several variants offline with three checks: commanded-torque match against the training policy in each phase, the oscillation band power on the target observations, and the spectral radius of the velocity-feedback loop at kp = 30 with delay 2.

```python
def make_variant(g, s_dyn, s_gq=None, arm_rows=range(7)):
    Wd=copy.deepcopy(W_orig)
    for r in arm_rows:
        Wd['W2'][r,:]*=g; Wd['b2'][r]*=g
    if s_dyn!=1.0:
        Wd=scale_inputs(Wd,list(range(35,42))+list(range(42,49)),s_dyn)
    s2=s_dyn if s_gq is None else s_gq
    if s2!=1.0: Wd=scale_inputs(Wd,[62,63],s2)
    return Wd
def phase_masks(O):
    h=O[:,:,13]; t=np.arange(O.shape[1])[None,:]*np.ones((O.shape[0],1))
    return {'pre-contact (h<0.1)':h<0.1,'turn 0.1-0.6':(h>=0.1)&(h<0.6),'turn 0.6-1.2':(h>=0.6)&(h<1.2),'late (h>=1.2)':h>=1.2}
def torque_match(Wd, kp_tg=30., kp_tr=50.):
    Pt=forward_clip(Wd,O_tg)[:,:,:7]*kp_tg*0.05     # edited policy in target (command torque)
    Pr=forward_clip(W_orig,O_tr)[:,:,:7]*kp_tr*0.05 # original policy in train
    mt=phase_masks(O_tg); mr=phase_masks(O_tr); res={}
    for k in mt:
        a=np.abs(Pt[mt[k]]).mean(0); b=np.abs(Pr[mr[k]]).mean(0); res[k]=(a/b).round(2)
    return res
Dm_signed=-Dv[:7,:7]
configs={'orig':(1.0,1.0),'g1.6 only':(1.6,1.0),'g1.6, s=1/g':(1.6,1/1.6),'g1.6, s=0.4':(1.6,0.4),'g1.3, s=0.77':(1.3,1/1.3),'g1.0, s=0.5':(1.0,0.5)}
for lab,(g,s) in configs.items():
    Wd=make_variant(g,s)
    bp=band_power(forward_clip(Wd,O_tg)[:,seg])/base
    rho30=spec_radius(Dm_signed,30,2,g*s)
    print(f'== {lab:14s}  rho(kp30,d2, vel-loop scale g*s={g*s:.2f}) = {rho30:.3f}   band ratio j0..grip: {bp.round(2)}')
    tm=torque_match(Wd)
    for k,v in tm.items(): print(f'     torque ratio (target edited kp30 / train orig kp50) {k:22s}',v)
```