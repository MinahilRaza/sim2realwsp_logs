HYPOTHESIS: the target differs from training only in contact and load dynamics (for example heavier cube, lower friction or weaker gripper), so the cube rises less or slips during lift. The "never lifts" and "drops" failures are then a policy that is sensitive near the lift threshold.

In the failed target episodes the cube is held (finger gap similar to training in ep 6) but rises only to about 0.83 m instead of 0.865 m. That suggests the arm lifts less when loaded, or that the cube slips. To discriminate, I'll fit a simple dynamics residual model on training transitions (analysis only, not the policy) and look at the transition residuals in the target data. First I need to know how joint_acc relates to joint_vel, and whether the arm response to the same actions differs when holding the cube.


```python
# relation of joint_acc to joint_vel differences
O = tr['obs']; A = tr['actions']
jv = O[:,:,31:38]; ja = O[:,:,38:45]
dv = (jv[:,1:]-jv[:,:-1])/0.05
print('corr acc[t+1] vs dv:', np.corrcoef(ja[:,1:].ravel(), dv.ravel())[0,1], ' acc[t] vs dv', np.corrcoef(ja[:,:-1].ravel(), dv.ravel())[0,1])
print('scale ratio', np.std(ja[:,1:])/np.std(dv))
# lift phase eef z comparison for episodes with both success: eef z, cube z at t=150..500
for e in [1,2,4,10,13]:
    print(e, 'eef z tr/tg', O_tr[e,200:500:100,47].round(3), O_tg[e,200:500:100,47].round(3), 'cube z', O_tr[e,200:500:100,2].round(3), O_tg[e,200:500:100,2].round(3))
# mean action during held phase (both lifted) for each action dim
mask = tr['is_success'][:20] & tg['is_success']
mask[:, :150] = False
print('n steps', mask.sum())
print('mean act tr', A_tr[mask].mean(0).round(3)); print('mean act tg', A_tg[mask].mean(0).round(3))
print('mean |obs diff| held per field')
for k,s in OBS_FIELDS.items():
    print(k, np.abs(O_tr[mask][:,s]-O_tg[mask][:,s]).mean().round(5), 'mean tr', O_tr[mask][:,s].mean().round(4), 'tg', O_tg[mask][:,s].mean().round(4))
```