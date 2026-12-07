HYPOTHESIS: The target executes every action with a fixed delay of 3 control steps (0.15 s), and the high-gain, memoryless feedback policy overshoots and oscillates because it acts on a state that is 3 steps old.

In the target the arm is frozen for 3 steps. From step 4 it reproduces exactly the training response to a0, and the gripper does the same. The lag regression puts the whole input coefficient (about 0.087) on a[t-3], where training has it on a[t]. Next I will check that the delay is exactly 3 for every episode, joint and the gripper, and look for a second change by comparing one-step residuals of the impedance model in both environments. I will also look at how the rollouts unfold phase by phase. A residual gap, or a delay that varies per episode, would refute a pure constant delay.

```python
w=np.sqrt(50.);dt=.05;E=np.exp(-w*dt)
av,bv=(1-w*dt)*E, 50*dt*E*0.05
aq,bq=dt*E, 0.05*(1-(1+w*dt)*E)
print('analytic v1=%.4f v0+%.4f a ; dq=%.4f v0+%.5f a'%(av,bv,aq,bq))
def resid(o,a,d,tr=(5,499)):
    R=[]
    for e in range(o.shape[0]):
        t=np.arange(max(tr[0],d),tr[1])
        pv=av*o[e,t,JV]+bv*np.clip(a[e,t-d,:7],-1,1)
        R.append(o[e,t+1,JV]-pv)
    return np.array(R)
for nm,o,a in [('T',oT,aT),('G',oG,aG)]:
    for d in range(0,6):
        r=resid(o,a,d); print(nm,d,'rms per joint',np.sqrt((r**2).mean((0,1))))
# per-episode best delay
for e in range(20):
    print(sg[e],G['success'][e].astype(int),'best d',np.argmin([ (resid(oG[e:e+1],aG[e:e+1],d)**2).mean() for d in range(7)]), end=' | ')
print()
# Residual before lift (contact free: far from cube) median abs per joint
for nm,o,a,d in [('T',oT,aT,0),('G',oG,aG,3)]:
    r=resid(o,a,d,(5,60)); print(nm,'early median|r|',np.median(np.abs(r),axis=(0,1)),'p99',np.percentile(np.abs(r),99,axis=(0,1)))
# gripper lag: qpos change vs act
def glag(o,a,d):
    t=np.arange(10,499); return np.mean([np.corrcoef(np.sign(a[e,t-d,7]),o[e,t+1,58])[0,1] for e in range(20)])
for nm,o,a in [('T',oT,aT),('G',oG,aG)]: print(nm,'grip corr by lag',[round(glag(o,a,d),3) for d in range(8)])
# phase timeline
def first(c): 
    i=np.argmax(c); return i if c.any() else -1
def summ(o,a,s):
    out=[]
    for e in range(20):
        d=np.linalg.norm(o[e,:,7:10],axis=1); z=o[e,:,2]
        out.append((sg[e],int(s[e][-1]),first(d<0.06),first(d<0.02),first(z>0.84),s[e].sum(),round(d[300:].mean(),3),round(z.max(),3),round(np.linalg.norm(o[e,150:,JV],axis=1).mean(),3)))
    return pd.DataFrame(out,columns=['seed','succ','t<6cm','t<2cm','tlift','nlift','d300+','zmax','|v|150+'])
print(summ(oT,aT,T['is_success'][sg])); print(summ(oG,aG,G['is_success']))
```