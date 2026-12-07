HYPOTHESIS: The target adds a 2-step (0.1 s) pure action delay on arm and gripper plus about 1.21x (kp-like) arm response; the policy computes its actions on the state 2 steps stale and this makes it oscillate and mistime the grasp. The fix should make the policy evaluate its state 2 steps ahead.

The measured first-step and steady gains match kp 75 versus 50 to three digits (ratio 1.425 predicted, 1.42 observed), so the stiffness is now as well pinned as the delay. Joint-acceleration magnitude is 2-4 times larger and velocity sign changes are up in the target, as expected from delay feedback. Slip drift is similar in both environments. I will now build the linear state predictor implied by the delay (q -> q + tau*v, kinematic Jacobians for eef_pos, cos, sin and gripper_to_cube, gripper_qpos + tau*qvel) as a data model, and test offline, on target episodes, how much it reduces the 2-step-ahead observation error. If the predictor is right, the edited policy's action at time t should match the original policy's action at the state actually reached at t+2. If errors do not shrink, the prediction needs the pending-action terms.

```python
std=np.sqrt(NORM['obs_var']+NORM['epsilon']) if 'obs_var' in NORM else None
print({k:(v if np.isscalar(v) else np.shape(v)) for k,v in NORM.items()})
# gripper_to_cube sign check
g2c=m[:,50,7:10]; print('g2c vs cube-eef', np.abs(g2c-(m[:,50,0:3]-m[:,50,45:48])).max(), 'vs eef-cube', np.abs(g2c-(m[:,50,45:48]-m[:,50,0:3])).max())
# 2-step-ahead prediction error of raw obs, in normalized units: std per obs index
std=np.sqrt(np.asarray(NORM['obs_var'],float)+float(NORM['epsilon'])); mean=np.asarray(NORM['obs_mean'],float)
names=[k for k in O for _ in range(O[k].stop-O[k].start)]
def err_table(o, tau, ts=(2,480)):
    pred=o.copy()
    pred[...,10:17]+=tau*o[...,31:38]
    pred[...,17:24]=np.cos(pred[...,10:17]); pred[...,24:31]=np.sin(pred[...,10:17])
    e0=[];e1=[]
    for t in range(ts[0],ts[1]):
        tr_=o[:,t+2]; e0.append((o[:,t]-tr_)/std); e1.append((pred[:,t]-tr_)/std)
    e0=np.sqrt((np.array(e0)**2).mean((0,1))); e1=np.sqrt((np.array(e1)**2).mean((0,1)))
    return e0,e1
for nm,o in (('train',m),('target',tgo)):
    for tau in (0.1,):
        e0,e1=err_table(o,tau)
        print(nm,'tau',tau)
        for k,s in O.items():
            print('  %-20s no-pred %.3f  v-pred %.3f'%(k, np.sqrt((e0[s]**2).mean()), np.sqrt((e1[s]**2).mean())))
```