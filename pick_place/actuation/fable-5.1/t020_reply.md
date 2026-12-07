HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm's velocity response is only ≈0.62× of training for the same commands (2-step dead time, half stiffness), so the cue fires too early and the coordination breaks.

The orientation fields are fixed ±45° yaw rotations of the FK flange frame (error < 1e-3), and the grip-site quaternion follows the canonical w>0 convention; eef_quat however mostly has w<0, so I need to identify its sign convention, and the lagged milk_to_eef_pos model has a 1.1 cm maximum error that I should localise (probably the first step, which is zero by construction). I will check those two details, then the finger dynamics (gripper_qpos/qvel response to a[7]) and the joint_acc filter, so the surrogate observation is complete.

```python
o=tr['obs'][0]
errs=np.array([np.abs(quat_to_R(o[t-1,52:56]).T@(o[t-1,7:10]-o[t-1,49:52])-o[t,0:3]).max() for t in range(1,500)])
print('milk_to_eef_pos lag-1 err: median %.5f, 95pct %.5f, argmax t=%d, first 3 err %s'%(np.median(errs), np.percentile(errs,95), errs.argmax()+1, np.round(errs[:3],5)))
print('obs[0,0:7]', o[0,0:7], ' obs[1,0:3]', o[1,0:3])
# eef_quat sign convention
Qall = tr['obs'][:, :, 52:56].reshape(-1,4)
print('eef_quat component sign fracs >0: x %.2f y %.2f z %.2f w %.2f'%tuple((Qall>0).mean(0)))
print('eef_quat sample', np.round(o[::100,52:56],3))
# does the sign flip within an episode? count sign flips of w along time where |w| > 0.05
w = tr['obs'][:, :, 55]; flips = ((np.sign(w[:,1:])!=np.sign(w[:,:-1])) & (np.abs(w[:,1:])>0.05)).sum(1); print('w sign flips per ep (first 10)', flips[:10])
# relative quaternion milk_to_eef_quat check: q_rel = q_eef^-1 * q_milk ? test both orders, lag 1
def qmul(a,b):
    x1,y1,z1,w1=a; x2,y2,z2,w2=b
    return np.array([w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2, w1*w2-x1*x2-y1*y2-z1*z2])
def qinv(a): return np.array([-a[0],-a[1],-a[2],a[3]])
for name,f in [('einv*m', lambda qe,qm: qmul(qinv(qe),qm)), ('m*einv', lambda qe,qm: qmul(qm,qinv(qe))), ('minv*e', lambda qe,qm: qmul(qinv(qm),qe)), ('e*minv', lambda qe,qm: qmul(qe,qinv(qm)))]:
    er=[]
    for t in range(1,500):
        p=f(o[t-1,52:56], o[t-1,10:14]); r=o[t,3:7]; er.append(min(np.abs(p-r).max(), np.abs(p+r).max()))
    print(name, 'max err', np.round(np.max(er),4), 'median', np.round(np.median(er),5))
print('milk_to_eef_quat w>0 frac', (tr['obs'][:,1:,6]>0).mean())
```