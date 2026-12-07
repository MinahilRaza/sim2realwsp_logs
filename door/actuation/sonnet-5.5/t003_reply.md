HYPOTHESIS: unknown

Target successes are much slower (first success around step 260-300, against 165-200 in training). The failures stall with the handle only turned to about 1.0-1.1 rad (training reaches 1.57) and the hinge stuck near 0.04. So the handle turning seems to meet resistance or be less effective. Before blaming the dynamics I'll check that the initial states match (step 0 observations). Then I'll find where the trajectories diverge, and test whether the action-to-joint-motion mapping (the 0.05*a target offset) or the arm response differs between environments.

```python
O_tr, O_tg = tr['obs'][:20], tg['obs']
A_tr, A_tg = tr['actions'][:20], tg['actions']
print('step0 max abs diff obs', np.abs(O_tr[:,0]-O_tg[:,0]).max())
# divergence over time: joint_pos diff
jp = OBS_FIELDS['joint_pos']
d = np.abs(O_tr[:,:,jp]-O_tg[:,:,jp]).max(2)
for t in [0,1,2,3,5,10,20,40,80]:
    print(t, np.round(d[:,t].mean(),4), 'action diff', np.round(np.abs(A_tr[:,t]-A_tg[:,t]).mean(),4))
# action -> joint delta relation: dq_{t+1} = q_{t+1}-q_t vs 0.05*a
def gain(O, A):
    q = O[:,:,jp]
    dq = q[:,1:]-q[:,:-1]
    a = A[:,:-1,:7]*0.05
    # regress dq on a per joint (diagnostic only, data model)
    out=[]
    for j in range(7):
        x=a[:,:,j].ravel(); y=dq[:,:,j].ravel()
        out.append((x*y).sum()/(x*x).sum())
    return np.round(out,3)
print('gain train', gain(O_tr,A_tr))
print('gain target', gain(O_tg,A_tg))
# action stats per phase
print('mean |a| train', np.round(np.abs(A_tr).mean((0,1)),3))
print('mean |a| tgt  ', np.round(np.abs(A_tg).mean((0,1)),3))
print('mean a train', np.round(A_tr.mean((0,1)),3)); print('mean a tgt', np.round(A_tg.mean((0,1)),3))
```