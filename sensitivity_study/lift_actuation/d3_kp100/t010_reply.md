HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the over-gained joint loops (0, 2, 4, 6) into a 10-16 step limit cycle. The cycle misplaces the first grasp and keeps the gripper command negative for several steps in a row, which opens the hand.

With the alignment fixed, the mechanism is clear. Gripper opening runs in hold are 1.0 steps long in training (p90 1) and 3.2 in the target (p90 6, max 8), long enough to open the gripper. First grasps in the target are shallower and off in x (zoff −0.02, x +0.02) than in training (−0.0004, −0.005). Descent commands on joints 1 and 3 are pre-clip 1-2.4 and 1.3, so a scale of about 0.6-1 on these two rows barely changes the descent, while the fast loops get detuned. Next I will look at the oscillatory modes only (the slow drift mode is the task motion), with the gain margin, the delay margin (d=2, 4, 5), and the value of dropping or reducing Kv and Ka. A robust design should keep all oscillatory modes at or below 1 with gain 1.3x and d=4.

```python
def modes(k,S,d,g=1.0,tau=0.,kv=1.,ka=1.):
    Kq,Kv,Ka=[m[:,:7] for m in KK[k]]; Sm=np.diag(S)*g; out=[]
    for i in range(len(Kq)):
        ev=np.linalg.eigvals(loopmat(Sm@Kq[i],Sm@(kv*Kv[i]+tau*Kq[i]),Sm@(ka*Ka[i]),d)); per=np.where(np.abs(np.angle(ev))>1e-3,2*np.pi/np.maximum(np.abs(np.angle(ev)),1e-9),1e9)
        m=per<60; z=ev[m]; j=np.argmax(np.abs(z)); out.append((abs(z[j]),per[m][j]))
    return np.array(out)
def table(nm,S,**kw):
    row=[]
    for k in phases:
        m=modes(k,S,3,**kw); row.append('%.3f/%.3f(T%.0f)'%(np.median(m[:,0]),np.percentile(m[:,0],90),np.median(m[:,1])))
    allm=lambda d,g: np.concatenate([modes(k,S,d,**{**kw,'g':g})[:,0] for k in phases])
    print('%-22s'%nm,' '.join(row),'| frac unstable(>1.005): d3 %.2f, d3 g1.3 %.2f, d4 %.2f, d5 %.2f, d2 %.2f, d0 %.2f'%tuple((allm(d,g)>1.005).mean() for d,g in [(3,1),(3,1.3),(4,1),(5,1),(2,1),(0,1)]))
print(list(phases))
S10=np.minimum(1,10/Kd)
for nm,S,kw in [('orig',np.ones(7),{}),('uniform .37',np.full(7,.37),{}),('uniform .25',np.full(7,.25),{}),('perjoint13',S_pj,{}),('perjoint10',S10,{}),('pj13 ka0',S_pj,dict(ka=0.)),('pj13 kv.5 ka0',S_pj,dict(kv=.5,ka=0.)),('pj13 lead.05',S_pj,dict(tau=.05)),('pj13 lead.1',S_pj,dict(tau=.1)),('pj10 lead.1',S10,dict(tau=.1)),('pj10 lead.15',S10,dict(tau=.15))]: table(nm,S,**kw)
print('S13',S_pj.round(3),'S10',S10.round(3))
for k in phases: print(k,'S10 slow ratio',round(float(slow(k,S10)),2),'S13',round(float(slow(k,S_pj)),2))
```