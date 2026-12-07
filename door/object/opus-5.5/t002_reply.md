HYPOTHESIS: unknown — initial observations are identical, so the target differs in dynamics (e.g. door/handle/latch stiffness, friction, arm gains or gravity), not geometry.

Success is 94% in training and 10% in the target (2/20); initial observations match exactly for paired episodes. I'll now find where the paired trajectories first diverge and in which fields. Given the same first action, any difference at step 1 shows the immediate dynamics change: joint motion means arm or controller; handle or hinge motion means the door. I'll also look at the task-phase timing: when the handle is reached, turned, and the door opened.

```python
A_tr, A_tg = tr['actions'], tg['actions']
for t in [1,2,3,5,10,20]:
    d = O_tg[:,t,:]-O_tr[:20,t,:]
    print('t',t, {k: float(np.abs(d[:,s]).max().round(5)) for k,s in OBS_FIELDS.items() if np.abs(d[:,s]).max()>1e-6})
# action diff at step 0
print('a0 diff', np.abs(A_tg[:,0]-A_tr[:20,0]).max())
# joint delta per step vs action at step 0
jp = OBS_FIELDS['joint_pos']
dq_tr = O_tr[:20,1,jp]-O_tr[:20,0,jp]; dq_tg = O_tg[:,1,jp]-O_tg[:,0,jp]
print('dq step1 train', dq_tr[0].round(5)); print('dq step1 target', dq_tg[0].round(5)); print('0.05*a', (0.05*A_tr[0,0,:7]).round(5))
```