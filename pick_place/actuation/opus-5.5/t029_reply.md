HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff. Its velocity signals are therefore about 0.7× the training size, and the policy reads that as "arriving", so it commands the gripper closed too early. Its delayed fast feedback also makes the joint and gripper commands oscillate. Both effects spoil the approach and grasp.

The counterfactual separates the two inputs. Scaling the joint_vel reading by 1.4 (the ratio of sustained speeds, training/target) on recorded target states brings the far-approach closing fraction from 0.29 down to 0.175, at the training level of 0.225, while closing at the grasp is kept (0.94). Scaling joint_acc does almost nothing for the gripper decision. So velocity calibration is a candidate component of the fix, but a single forward pass cannot show what happens once the loop is closed through the delayed, softer servo. That is where the oscillation arises. So I'll build a short-horizon local loop model fitted entirely to the recorded data, for evaluation only, never for setting weights. It has three parts: the per-joint linear step maps (velocity, acceleration, position from the previous velocity and the applied action, delay 0 or 2), a local linear map from joint positions to the hand and carton-relative features, and the gripper as a sign(a7) integrator with a fitted finger response. This run fits and checks the joint and finger parts in both environments. The probe is trustworthy if these one-step models reach R² ≥ 0.95 for the joints and about ≥ 0.85 for the finger.

```python
def fit_joint_maps(obs, act, d, steps=slice(10,490)):
    q = obs[:,:,jp]; qd = obs[:,:,OBS_FIELDS['joint_vel']]; acc = obs[:,:,OBS_FIELDS['joint_acc']]
    idx = np.arange(steps.start, steps.stop); M = np.zeros((7,3,2)); R2 = np.zeros((7,3))
    for j in range(7):
        X = np.stack([qd[:, idx, j].ravel(), np.clip(act[:, idx-d, j],-1,1).ravel()],1)
        for k, y in enumerate([qd[:, idx+1, j].ravel(), acc[:, idx+1, j].ravel(), (q[:, idx+1, j]-q[:, idx, j]).ravel()]):
            c,*_ = np.linalg.lstsq(X, y, rcond=None); M[j,k] = c; R2[j,k] = 1-(y-X@c).var()/y.var()
    return M, R2
JM_tr, R2_tr = fit_joint_maps(obs_tr, act_tr, 0); JM_tg, R2_tg = fit_joint_maps(obs_tg, act_tg, 2)
print('train joint map R2 [vel, acc, dq]:\n', R2_tr.round(3).T); print('target joint map R2:\n', R2_tg.round(3).T)
print('target/train ratio of action coefficient [vel, acc, dq]:\n', (JM_tg[:,:,1]/JM_tr[:,:,1]).round(2).T)
# finger model with limits: df = p*df_prev + q*(tgt - f), f clipped to [0, 0.04]; qvel1 = r*df + s*df_prev
def finger_fit(obs, act, d, pf, E):
    c = recon_c(act[:E], d); f = obs[:E,:,60]; fv = obs[:E,:,62]
    X=[]; y=[]; Xv=[]; yv=[]
    for e in range(E):
        gr = pf[e,1] if pf[e,1]>=0 else 499
        dd = np.linalg.norm(obs[e,:,7:10]-obs[e,:,49:52],axis=-1)
        for t in range(2, min(gr,498)):
            if dd[t] < 0.07: break       # stop before possible finger-carton contact
            tgt = 0.02*(1-c[e,t+1]); X.append([f[e,t]-f[e,t-1], tgt-f[e,t]]); y.append(f[e,t+1]-f[e,t])
            Xv.append([f[e,t+1]-f[e,t], f[e,t]-f[e,t-1], tgt-f[e,t+1]]); yv.append(fv[e,t+1])
    X,y,Xv,yv = map(np.array,(X,y,Xv,yv))
    c1,*_ = np.linalg.lstsq(X,y,rcond=None); c2,*_ = np.linalg.lstsq(Xv,yv,rcond=None)
    return c1, 1-(y-X@c1).var()/y.var(), c2, 1-(yv-Xv@c2).var()/yv.var(), len(y)
for nm, o, a, pfx, E, d in [('train',obs_tr,act_tr,tr['phase_first_step'],60,0),('target',obs_tg,act_tg,tg['phase_first_step'],20,2),('target d1',obs_tg,act_tg,tg['phase_first_step'],20,1)]:
    c1, r1, c2, r2, n = finger_fit(o, a, d, pfx, E)
    print(nm, 'df model', c1.round(3), 'R2', round(r1,3), '| qvel model', c2.round(2), 'R2', round(r2,3), 'n', n)
```