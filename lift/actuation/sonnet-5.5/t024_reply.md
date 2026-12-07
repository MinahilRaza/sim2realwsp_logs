HYPOTHESIS: the delayed and softer plant turns parts of the policy's joint-level feedback into slow, arm-following oscillations (mostly in the wrist joints 4 and 6, and joint 2), because feedback on velocity and acceleration, which was tuned for an immediate, stiffer plant, now acts through a 2-step delay. This disturbs the grasp.

The acc-pathway contribution is large and period-2 in training (std 0.25–0.4 per joint) but smaller and slow (period 14) in the target for joints 4 and 6 (std 0.26 and 0.22, correlation with a[t] of 0.82 and 0.73). To test whether the target loop is actually less stable I'll do a small-signal analysis of the closed loop. I'll estimate how the position-type observations respond to joint motion from data (kinematics), linearize the network by finite differences (counterfactual forward passes, no backprop), combine it with the fitted plant (kp 50 and no delay vs kp 25 and delay 2), and compare the loop eigenvalues. First step: the kinematic maps and policy Jacobians for the approach and hold phases.

```python
rng=np.random.default_rng(0)
pos_idx=np.r_[0:31,45:56]          # position-type obs (not vel/acc/gripper)
def kin_map(O,mask_fn):
    X=[];Y=[]
    for e in range(O.shape[0]):
        m=mask_fn(O[e])[:-1]
        dq=(O[e,1:,10:17]-O[e,:-1,10:17])[m]; dO=(O[e,1:,:][:,pos_idx]-O[e,:-1,:][:,pos_idx])[m]
        X.append(dq);Y.append(dO)
    X=np.concatenate(X);Y=np.concatenate(Y)
    M=np.linalg.lstsq(X,Y,rcond=None)[0].T      # (nobs, 7)
    r2=1-((Y-X@M.T)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
    return M,r2
approach_mask=lambda o:(o[:,56]>0.0385)&(np.arange(500)<250)&(np.linalg.norm(o[:,7:10],axis=1)<0.12)
hold_mask=lambda o:(np.arange(500)>=200)&(o[:,56]<0.03)&(o[:,2]>0.835)
M_app,r2a=kin_map(O_tr,approach_mask); M_hold,r2h=kin_map(O_tr,hold_mask)
print("kin map R2 (approach) by field:",{k:round(float(np.mean(r2a[[i for i,pi in enumerate(pos_idx) if s.start<=pi<s.stop]])),2) for k,s in OBS_FIELDS.items() if k in('cube_pos','gripper_to_cube_pos','eef_pos','eef_quat','joint_pos','cube_quat')})
print("kin map R2 (hold) by field:",{k:round(float(np.mean(r2h[[i for i,pi in enumerate(pos_idx) if s.start<=pi<s.stop]])),2) for k,s in OBS_FIELDS.items() if k in('cube_pos','gripper_to_cube_pos','eef_pos','eef_quat','joint_pos','cube_quat')})
# policy jacobian wrt each obs index by central finite differences (normalised step 0.2 sd), clip-aware, averaged over states
def jac_obs(obs, idxs, h=0.2):
    J=np.zeros((len(idxs),8))
    for n,i in enumerate(idxs):
        op=obs.copy(); om=obs.copy(); op[:,i]+=h*sd[i]; om[:,i]-=h*sd[i]
        ap=act(Wd,op); am=act(Wd,om); a0=act(Wd,obs); gate=(np.abs(a0)<1).astype(float)   # clip-aware (actions saturated -> zero slope)
        J[n]=(gate*(ap-am)/(2*h*sd[i])).mean(0)
    return J
def phase_states(O,mask_fn,E):
    return np.concatenate([O[e][mask_fn(O[e])] for e in range(E)])
S_app_tg=phase_states(O_tg,approach_mask,20); S_hold_tg=phase_states(O_tg,hold_mask,20)
S_app_tr=phase_states(O_tr,approach_mask,100); S_hold_tr=phase_states(O_tr,hold_mask,100)
print("state counts",len(S_app_tr),len(S_hold_tr),len(S_app_tg),len(S_hold_tg))
Jq={};Jv={};Ja={}
for nm,S,M in (("app_tr",S_app_tr,M_app),("app_tg",S_app_tg,M_app),("hold_tr",S_hold_tr,M_hold),("hold_tg",S_hold_tg,M_hold)):
    S=S[rng.choice(len(S),min(len(S),1500),replace=False)]
    Jp=jac_obs(S,list(pos_idx))            # (42,8)
    Jq[nm]=M.T@Jp                            # (7,8): d action / d joint-position (total)
    Jv[nm]=jac_obs(S,list(range(31,38))); Ja[nm]=jac_obs(S,list(range(38,45)))
    print(nm,"mean |Jq|",np.abs(Jq[nm][:,:7]).mean().round(2),"mean |Jv|",np.abs(Jv[nm][:,:7]).mean().round(2),"mean |Ja|",np.abs(Ja[nm][:,:7]).mean().round(3))
```