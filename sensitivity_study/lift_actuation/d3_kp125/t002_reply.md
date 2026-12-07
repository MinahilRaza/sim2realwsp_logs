HYPOTHESIS: unknown. The initial states are identical and the policy is the same deterministic function, so the difference must come from the dynamics after step 0 (arm or gripper actuation, contact, cube physics).

The initial observations match exactly, and the recorded actions equal the policy output to within 3e-8 in both environments, so observations and actions are passed through unchanged. Matched training episodes return about 410, while target successes return between 213 and 413, so even the target successes are slower or reach the lifted state late. I will now fit models of the arm response from the data alone: joint displacement per step against commanded action, joint by joint, and the same for the gripper. I will also compare the first 40 steps of matched episodes. If the arm responds less per unit of action, or the gripper moves differently, the first divergence will show which channel changed.

```python
def ep(i): return tr['obs'][i],tr['actions'][i],tg['obs'][idx.index(i)],tg['actions'][idx.index(i)]
F=OBS_FIELDS
# first-step displacement: matched first action is identical
for j in range(7):
    dq_tr=tr['obs'][idx,1,10+j]-tr['obs'][idx,0,10+j]
    dq_tg=tg['obs'][:,1,10+j]-tg['obs'][:,0,10+j]
    print('joint',j,'a0 mean',tr['actions'][idx,0,j].mean().round(3),'dq train',dq_tr.mean().round(5),'dq target',dq_tg.mean().round(5))
# regression of dq over step vs action, vel (linear model fit on data only)
def fit(d,eps,j):
    o=d['obs'][eps];a=d['actions'][eps]
    dq=(o[:,1:,10+j]-o[:,:-1,10+j]).ravel()
    X=np.stack([a[:,:-1,j].ravel(),o[:,:-1,31+j].ravel(),np.ones(dq.size)],1)
    c,res,_,_=np.linalg.lstsq(X,dq,rcond=None)
    return c
for j in range(7):
    print('joint',j,'train fit [a, qvel, const]',np.round(fit(tr,idx,j),4),'target',np.round(fit(tg,range(20),j),4))
g_tr=tr['obs'][idx,:60,56]-tr['obs'][idx,:60,57]; g_tg=tg['obs'][:,:60,56]-tg['obs'][:,:60,57]
print('finger opening at steps 0,5,10,20,30,40,50:'); print(np.round(g_tr.mean(0)[[0,5,10,20,30,40,50]],4)); print(np.round(g_tg.mean(0)[[0,5,10,20,30,40,50]],4))
print('|eef diff| per step matched (mean over 20)'); print(np.round(np.abs(tr['obs'][idx,:40,45:48]-tg['obs'][:,:40,45:48]).mean(0)[[1,2,3,5,10,20,30,39]],4))
```