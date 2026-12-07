HYPOTHESIS: in the target environment the joints move more for the same actions (mean |dq| per step is about 1.5–2x the training value), so either the arm dynamics changed (gain, damping, oscillation) or the observations are noisier.

The fitted action-to-dq slopes are only slightly larger in the target, but the mean absolute joint change per step is much larger and its correlation with the action is lower. That pattern fits extra motion not explained by the commanded action: oscillation, lower damping, or noise in the observations. To tell these apart, I will compare the step-0 observations of matched seeds, which should match exactly if only the dynamics changed. I will also check whether the recorded joint_vel agrees with the finite-difference velocity (dq/0.05), and look at the frequency content of dq. If step-0 observations differ, or dq disagrees with joint_vel, that means observation corruption. If they agree but dq oscillates, that means a dynamics change.

```python
o_tr = tr['obs'][:20]; o_tg = tg['obs']
d0 = np.abs(o_tr[:,0]-o_tg[:,0])
print('step0 max abs diff per field:')
for k,s in OBS_FIELDS.items(): print('  %-22s %.2e' % (k, d0[:, s].max()))
d1 = np.abs(o_tr[:,1]-o_tg[:,1]); print('step1 diff max by field', {k: round(float(d1[:,s].max()),5) for k,s in OBS_FIELDS.items()})
print('actions step0 diff', np.abs(tr['actions'][:20,0]-tg['actions'][:,0]).max())
# consistency of joint vel with finite difference
for name, d in [('train', tr), ('target', tg)]:
    q = d['obs'][:,:,19:26]; v = d['obs'][:,:,40:47]
    fd = (q[:,1:]-q[:,:-1])/0.05
    vm = 0.5*(v[:,1:]+v[:,:-1])
    print(name, 'corr fd vs vel per joint', np.round([np.corrcoef(fd[...,j].ravel(), vm[...,j].ravel())[0,1] for j in range(7)],3),
          'rms fd', np.round(np.sqrt((fd**2).mean((0,1))),3), 'rms vel', np.round(np.sqrt((v**2).mean((0,1))),3))
```