HYPOTHESIS: robot0's gripper in the target moves at about 0.55x its training speed. Opening goes 0.0040 m/step in gap against 0.0073 in training, while robot1 is unchanged at 0.0073. The policy's lift, timed for the fast gripper, starts before robot0's grasp is secure.

The free-opening speed gives a clean ratio for robot0: 0.00397 / 0.00729 = 0.545, with robot1 unchanged. The closing statistics were dominated by fingers resting on the handle, so I will repeat them using only steps where the fingers actually move (gap shrinking by more than 0.5 mm per step). Then I will run the planned sweep. On training states around robot0's grasp onset, I will set robot0's finger velocity input to a range of closing speeds and record robot0's and robot1's lift drive and a[7]. That shows whether the network's "wait while closing" response is graded with speed, which would justify rescaling the velocity reading.

```python
for robot in [0,1]:
    qi = 65 if robot==0 else 115; ai = 7 if robot==0 else 15
    for nm,d,nE in [('train',tr,100),('target',tg,20)]:
        cl=[]
        for e in range(nE):
            o=d['obs'][e]; a=d['actions'][e]; g=o[:,qi]-o[:,qi+1]
            for t in range(4,498):
                if np.all(a[t-4:t+1,ai]>0) and 0.03<g[t]<0.07 and g[t+1]-g[t]<-0.0005: cl.append(g[t+1]-g[t])
        cl=np.array(cl); print('robot',robot,nm,'moving close n',len(cl),'median %.5f p25 %.5f p75 %.5f'%(np.median(cl),*np.percentile(cl,[25,75])))
# sweep robot0 closing velocity input at grasp-onset training states
for v in [0,0.02,0.039,0.06,0.08,0.10]:
    S2=S.copy(); S2[:,67]=-v; S2[:,68]=v
    a2=np.asarray(policy_act(W,S2))
    print('v',v,' lz0 %.6f lz1 %.6f a7 %.3f a15 %.3f'%(lz0(a2).mean(), lz1(a2).mean(), a2[:,7].mean(), a2[:,15].mean()))
```