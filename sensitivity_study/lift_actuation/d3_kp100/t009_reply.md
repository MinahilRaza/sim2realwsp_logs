HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the over-gained joint loops into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command, while the descent itself (joints 1 and 3 saturated) is little affected.

My grasp alignment was wrong: the gripper starts at width 0.042, so the condition triggered at t=0 and the sub-results based on it are invalid. I am redoing it with t>30. The minimum eef height is still useful. Training grasps range over 0.811-0.834 m, with table contact at about 0.811. The target has the same range, so the delay causes no deep overshoot into the table. I will realign and compare the grasp height offset, lateral offset and transition commands between training and target. If the target grasp is shallower or off-centre, the approach also needs attention.

```python
def tgrasp(o):
    w_=(o[:,:,56]-o[:,:,57]); out=[]
    for e in range(len(o)):
        c=(w_[e]<0.06)&(np.arange(500)>30); out.append(first(c))
    return np.array(out)
tg=tgrasp(X); ii=np.arange(len(succ)); print('train t',tg)
for k in range(-24,40,3):
    tt=tg+k; ob=X[ii,tt]
    print('%4d'%k,OUT[ii,tt].mean(0).round(2),'zoff %.3f eefz %.3f w %.3f cz %.3f'%(ob[:,9].mean(),ob[:,47].mean(),(ob[:,56]-ob[:,57]).mean(),ob[:,2].mean()),'v',ob[:,[32,34,36]].mean(0).round(3), 'grip out std %.2f'%OUT[ii,tt,7].std())
OA=T['obs']; tA=tgrasp(OA); ok=np.where((tA>0)&(T['success']==1))[0]; ob=OA[ok,tA[ok]]; 
print('train all succ: zoff mean %.4f sd %.4f range %.3f %.3f | x mean %.3f sd %.3f y mean %.3f sd %.3f'%(ob[:,9].mean(),ob[:,9].std(),ob[:,9].min(),ob[:,9].max(),ob[:,7].mean(),ob[:,7].std(),ob[:,8].mean(),ob[:,8].std()))
bad=np.where(T['success']==0)[0]; ob=OA[bad,tA[bad]]; print('train fails zoff',ob[:,9].round(3),'x',ob[:,7].round(3),'y',ob[:,8].round(3))
tG=tgrasp(oG); ob=oG[np.arange(20),tG]; print('target t',tG,'\n zoff',ob[:,9].round(3),'\n x',ob[:,7].round(3),'\n y',ob[:,8].round(3))
# gripper action sign-run lengths in hold
def runs(a,s):
    L=[]
    for e in range(len(a)):
        n=0
        for t in range(150,500):
            if not s[e,t]: n=0; continue
            if a[e,t,7]<0: n+=1
            else:
                if n: L.append(n)
                n=0
    return np.array(L)
for nm,a,s in [('T',T['actions'],T['is_success']),('G',aG,G['is_success'])]:
    L=runs(a,s); print(nm,'opening runs in hold: n',len(L),'mean',L.mean().round(2),'p90',np.percentile(L,90),'max',L.max(),'per 100 held steps',round(100*len(L)/s[:,150:].sum(),1))
```