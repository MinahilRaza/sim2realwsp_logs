HYPOTHESIS: the target environment makes the arm respond more slowly or weakly to the same actions (every phase arrives about 1.5x later), so the timed sequence gets out of step and often fails.

Target success is 55% against 86% in training. The target phases come later, for example grasp at 113 against 80 in episode 0. Episodes that fail often never reach lift. I will now check the early steps, where the initial states match. If the observations at step 0 agree but the joint motion per unit action differs, the actuation or the dynamics changed. I will also compare gripper behaviour and any other observation channel that differs systematically.

```python
import numpy as np
O_tr, A_tr = tr['obs'][:20], tr['actions'][:20]
O_tg, A_tg = tg['obs'], tg['actions']
sl = OBS_FIELDS
# step 0 equality
print("step0 obs max abs diff:", np.abs(O_tr[:,0]-O_tg[:,0]).max(axis=0).round(4)[:20])
print("step0 action diff:", np.abs(A_tr[:,0]-A_tg[:,0]).max())
# Per-step joint displacement vs action
def resp(O, A):
    q = O[:,:,sl['joint_pos']]
    dq = q[:,1:]-q[:,:-1]
    a = A[:,:-1,:7]
    return dq, a
for name,(O,A) in {'train':(O_tr,A_tr),'target':(O_tg,A_tg)}.items():
    dq,a = resp(O,A)
    # regression slope dq on 0.05*a per joint over first 60 steps
    sls=[]
    for j in range(7):
        x=(0.05*a[:,:60,j]).ravel(); y=dq[:,:60,j].ravel()
        sls.append((x@y)/(x@x))
    print(name,'slope dq vs 0.05a (first 60 steps):',np.round(sls,3))
    print(name,'mean |dq| first 60:', np.abs(dq[:,:60]).mean().round(4), 'mean |a|:', np.abs(a[:,:60]).mean().round(3))
# first steps comparison of actions
print("mean |action| first 100 steps train vs target per dim")
print(np.abs(A_tr[:,:100]).mean(axis=(0,1)).round(3))
print(np.abs(A_tg[:,:100]).mean(axis=(0,1)).round(3))
# check joint_pos at step 1..5 for ep 0
for t in range(6):
    print(t, np.round(O_tr[0,t,sl['joint_pos']],4), np.round(O_tg[0,t,sl['joint_pos']],4))
print('act0', np.round(A_tr[0,:6,:],3))
print('act0 tg', np.round(A_tg[0,:6,:],3))
```