HYPOTHESIS: The target has an action delay of about 3 steps (the arm is frozen at steps 1 to 3 while the cube still settles normally) and a weaker arm response (saturated joint 1 cruises at about 0.113 rad/s instead of 0.158), so the policy acts on stale feedback and is slow.

In the target all arm joints stay exactly still until about step 4, while the cube drops 11.5 mm in the first step in both environments. That makes it an actuation delay and not an observation delay. The cruise velocity at a=1 is also only about 72% of the training value, which could be a smaller action scale, a lower kp or extra damping. I will now identify per-joint models v[t+1] = α·v[t] + β·u[t−k] + c on contact-free phases in both environments, scanning the delay k for the arm and the gripper. If one k fits sharply and the lag and gain terms differ, that separates the delay from the gain change.

```python
def fit(D, idx, j, k, t0=6, t1=60, usepos=False):
    X=[];Y=[]
    for e in idx:
        q=D['obs'][e][:,O['joint_pos']][:,j]; v=D['obs'][e][:,O['joint_vel']][:,j]; u=D['actions'][e][:,j]
        for t in range(max(t0,k),t1):
            X.append([v[t],u[t-k],1]); Y.append(v[t+1])
    X=np.array(X);Y=np.array(Y); w,_,_,_=np.linalg.lstsq(X,Y,rcond=None)
    r=Y-X@w; return w, 1-r.var()/Y.var(), r.std()
for name,D in [('train',tr),('target',tg)]:
    idx=range(len(D['success'])) if name=='target' else m
    for j in range(7):
        res=[fit(D,idx,j,k) for k in range(0,7)]
        print(name,'j',j,'R2 by k',np.array([r[1] for r in res]),'best',int(np.argmax([r[1] for r in res])), 'w',res[int(np.argmax([r[1] for r in res]))][0])
# first moving step
for e in range(20):
    v=np.abs(tg['obs'][e][:,O['joint_vel']]).max(1); g=np.abs(tg['obs'][e][:,O['gripper_qvel']]).max(1)
    print(seeds[e],'first arm move',int(np.argmax(v>5e-3)),'first gripper move',int(np.argmax(g>5e-3)), 'gq0..6',tg['obs'][e,:7,56])
```