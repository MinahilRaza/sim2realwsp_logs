HYPOTHESIS: The target environment delays every action by 3 control steps (150 ms). The policy, trained without delay, acts on a state that is 150 ms stale relative to when its action takes effect, so its closed loop becomes oscillatory or mistimed.

The evidence for a 3-step delay is strong. The first arm motion is at step 4 in all 20 target episodes (step 1 in training), and the R2 of the lag model peaks at k = 3 for all joints (joint 0: 1.000 versus 0.966 at k = 0; joint 5: 0.998 versus 0.937). The gripper lag correlation also peaks at k = 3. I have not yet shown that the delay is the only difference, so I will refit the plant with lag 3 and compare its coefficients with training. I will also check the gripper timing separately. Then I will look at the trajectories of the failing episodes to see what delay does to them: in which phase do they diverge (reach, descent, grasp, lift), and do the joint velocities oscillate? If the delayed-action model reproduces the target motion with the same coefficients as training, the cause is delay and not changed gains.

```python
dt=0.05
def plant(d,eps,k):
    o=d['obs'][eps];a=d['actions'][eps];T=o.shape[1]; cs=[];r2s=[]
    for j in range(7):
        q=o[:,:,10+j];v=o[:,:,31+j]
        y=np.stack([(q[:,k+1:]-q[:,k:-1]).ravel(),v[:,k+1:].ravel()],1)
        X=np.stack([a[:,:T-1-k,j].ravel(),v[:,k:-1].ravel()],1)
        c,_,_,_=np.linalg.lstsq(X,y,rcond=None); r2=1-((X@c-y)**2).sum(0)/((y-y.mean(0))**2).sum(0)
        cs.append(c.ravel()); r2s.append(r2)
    return np.array(cs),np.array(r2s)
ctr,r2tr=plant(tr,idx,0); ctg,r2tg=plant(tg,range(20),3)
print('plant [dq/da, dv/da, dq/dv, dv/dv] train k=0'); print(np.round(ctr,4))
print('target k=3'); print(np.round(ctg,4)); print('R2 train',np.round(r2tr,4)); print('R2 target',np.round(r2tg,4))
# phase summary
for e in range(20):
    s=idx[e]; o=tg['obs'][e]; ot=tr['obs'][s]
    lift_t=np.argmax(tg['is_success'][e]); lift_s=np.argmax(tr['is_success'][s])
    print('seed',s,'tg_succ',bool(tg['success'][e]),'n lifted steps tg',int(tg['is_success'][e].sum()),'tr',int(tr['is_success'][s].sum()),'first lift tg',int(lift_t),'tr',int(lift_s),'cube z max tg',round(float(o[:,2].max()),3),'joint vel std ratio tg/tr',round(float(np.abs(o[:,31:38]).std()/np.abs(ot[:,31:38]).std()),2),'final gripper',round(float(o[-1,56]-o[-1,57]),3))
```