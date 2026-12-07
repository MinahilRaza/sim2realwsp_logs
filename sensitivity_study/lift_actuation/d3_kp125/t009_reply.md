HYPOTHESIS: A 3-step (150 ms) action delay plus a 1.22 times stronger arm response makes the policy's closed loop unstable (a limit cycle at about 1.3 Hz). The same delay also makes the gripper command flip at the wrong times, so grasps and lifts fail.

The counterfactuals show that the fast velocity inputs drive the arm and gripper actions most (clamping joint_vel to its mean changes the arm action by 0.32 and a7 by 0.42, and flips a7's sign on 26% of states). Closing the gripper is not a pure function of a7's value: a7 near -1 opens at 0.0048 per step, and intermediate values move it almost not at all, so a7 acts like a saturating integrator. I want to design the fix from a control analysis and not by trial and error, so I will now get the arm kinematics (the Jacobian of eef position and orientation) from the data by regressing one-step changes on joint changes. If a constant Jacobian fits well (R2 near 1 at the mean), then a first-order prediction of the state after the delay can be written into W0. I also measure the policy's gain matrix K = d action / d state by forward-pass finite differences in the approach and hold phases.

```python
def kin_fit(d,eps):
    o=d['obs'][eps]; q=o[:,:,10:17].reshape(-1,7)
    dq=(o[:,1:,10:17]-o[:,:-1,10:17]).reshape(-1,7); qm=(o[:,:-1,10:17]+o[:,1:,10:17]).reshape(-1,7)/2
    q0=q.mean(0)
    Phi=np.concatenate([dq]+[dq*(qm[:,[k]]-q0[k]) for k in range(7)],1)  # constant + linear-in-q Jacobian
    out={}
    for nm in ('eef_pos','eef_quat','eef_quat_site'):
        sl=F[nm]; dx=(o[:,1:,sl]-o[:,:-1,sl]).reshape(-1,sl.stop-sl.start)
        c0=np.linalg.lstsq(dq,dx,rcond=None)[0]; c1=np.linalg.lstsq(Phi,dx,rcond=None)[0]
        r0=1-((dq@c0-dx)**2).sum(0)/((dx-dx.mean(0))**2).sum(0); r1=1-((Phi@c1-dx)**2).sum(0)/((dx-dx.mean(0))**2).sum(0)
        out[nm]=(c0,r0,c1,r1)
    return out
k=kin_fit(tr,idx)
for nm in k: print(nm,'const-J R2',np.round(k[nm][1],3),'linear-J R2',np.round(k[nm][3],3))
print('eef_pos const J (3x7)'); print(np.round(k['eef_pos'][0].T,3))
# is eef position jacobian the same in target data?
kt=kin_fit(tg,list(range(20)))
print('target eef J const R2',np.round(kt['eef_pos'][1],3)); print(np.round(kt['eef_pos'][0].T,3))
print('gtc + eef = cube?', np.abs(tr['obs'][:,:,7:10]+tr['obs'][:,:,45:48]-tr['obs'][:,:,0:3]).max())
```