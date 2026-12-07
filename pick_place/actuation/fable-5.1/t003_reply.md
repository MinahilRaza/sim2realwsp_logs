HYPOTHESIS: the target environment has different arm dynamics (the same joint-position action at step 0 produces a different joint displacement), so the policy's open-loop timing/reach is thrown off; the exact nature (gain, scaling, lag, or per-joint) is still to be determined.

Observations diverge already at step 1 with identical initial observations and identical step-0 actions, so the difference is in how the robot responds to the action, not in the object or the initial state. I will now quantify the response: for each joint, regress the per-step change in joint position on the commanded action increment (0.05·a) in both environments, over the first few steps and over whole episodes, and also look at joint velocities. If the ratio of achieved to commanded displacement is uniformly smaller/larger, that indicates a controller gain or action-scale change; if one joint behaves differently, a joint-specific change; if the response is delayed, a latency change.

```python
jp_tr = tr['obs'][:, :, 14:21]; jp_tg = tg['obs'][:, :, 14:21]
jv_tr = tr['obs'][:, :, 35:42]; jv_tg = tg['obs'][:, :, 35:42]
a_tr = tr['actions'][:, :, :7]; a_tg = tg['actions'][:, :, :7]
# step-0 response: delta joint pos after first action
d0_tr = jp_tr[:20,1]-jp_tr[:20,0]; d0_tg = jp_tg[:20,1]-jp_tg[:20,0]
print('commanded (0.05*a0) ep0:', np.round(0.05*a_tr[0,0],4))
print('achieved train ep0      :', np.round(d0_tr[0],4))
print('achieved target ep0     :', np.round(d0_tg[0],4))
print('ratio train/target first-step per joint (median over eps):', np.round(np.median(d0_tg/d0_tr,0),3))
# whole-episode regression: delta_jp[t] vs 0.05*a[t], per joint, slope through origin
def slope(a, jp, T=slice(0,500)):
    x = 0.05*a[:, T][:, :-1].reshape(-1,7); y = (jp[:, T][:,1:]-jp[:, T][:,:-1]).reshape(-1,7)
    return (x*y).sum(0)/(x*x).sum(0), np.corrcoef(x[:,0],y[:,0])[0,1]
print('train slope', np.round(slope(a_tr, jp_tr)[0],3))
print('target slope', np.round(slope(a_tg, jp_tg)[0],3))
# joint velocity magnitude
print('mean |jv| train', np.round(np.abs(jv_tr).mean((0,1)),3))
print('mean |jv| target', np.round(np.abs(jv_tg).mean((0,1)),3))
# steps 1..5 of ep0 joint pos trajectory, joint 0..6
for t in range(0,6):
    print(t, 'a', np.round(a_tr[0,t],2), 'jp tr', np.round(jp_tr[0,t],3), 'jp tg', np.round(jp_tg[0,t],3))
```