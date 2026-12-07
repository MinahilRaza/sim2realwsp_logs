HYPOTHESIS: The target has a changed actuation or dynamics response (delay, gain or inertia), because the initial observations and first actions are identical but every joint and the gripper differ after one step.

Step 0 is identical in both environments, so sensors and geometry look the same at reset. After one step all seven joints and the gripper differ by a similar amount, which looks like a uniform actuation effect. I will compare the per-step displacement with the commanded action in both environments, and correlate it with lagged actions to separate delay from gain. If it is a delay, the target response at step t will match a[t-k] and the first k responses will ignore a0. If it is a gain, the response will be proportional from step 1.

```python
JP,JV,JA=OBS_FIELDS['joint_pos'],OBS_FIELDS['joint_vel'],OBS_FIELDS['joint_acc']
for e in [0,1]:
    print('seed',sg[e]); print('a0',aT[e,0]); print('a1 T',aT[e,1]); print('a1 G',aG[e,1])
    for t in range(1,5):
        print('t',t,'dq T',(oT[e,t]-oT[e,t-1])[JP],'G',(oG[e,t]-oG[e,t-1])[JP])
        print('    v T',oT[e,t][JV],'G',oG[e,t][JV])
    print('grip T',oT[e,:8,56],'G',oG[e,:8,56]); print('grip act T',aT[e,:8,7],'G',aG[e,:8,7])
# lag regression: v[t+1] on v[t], a[t],a[t-1],...a[t-5], per joint, early phase & all
def lagreg(o,a,j,K=6,t0=10,t1=500,c=None):
    X=[];Y=[]
    for e in range(o.shape[0]):
        for t in range(t0,t1-1):
            X.append(np.r_[o[e,t,JV][j],[a[e,t-k,j] for k in range(K)],1]);Y.append(o[e,t+1,JV][j])
    X=np.array(X);Y=np.array(Y);c=np.linalg.lstsq(X,Y,rcond=None)[0];r=Y-X@c
    return c,1-r.var()/Y.var()
for rng in [(8,40),(40,499)]:
    print('range',rng)
    for j in range(7):
        cT,rT=lagreg(oT,aT,j,t0=rng[0],t1=rng[1]);cG,rG=lagreg(oG,aG,j,t0=rng[0],t1=rng[1])
        print(j,'T',cT,round(rT,3),'G',cG,round(rG,3))
# action saturation fractions and action size
for nm,a in [('T',aT),('G',aG)]:
    print(nm,'sat frac',(np.abs(a)>=0.999).mean((0,1)),'mean|a|',np.abs(a).mean((0,1)), 'mean|da|',np.abs(np.diff(a,axis=1)).mean((0,1)))
```