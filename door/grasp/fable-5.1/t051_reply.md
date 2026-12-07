HYPOTHESIS: the target gripper does not close when commanded in the contact phases (30+ consecutive close commands leave the fingers fully open at 0.040 in ep 1), so the policy cannot hook the handle; need to establish whether the gripper's force/speed is reduced or it is blocked by geometry.

In target ep 1 the policy commanded a7 ≈ +0.5…+0.7 for over 30 consecutive steps from t=226 while the fingers stayed at 0.0400; in training the same commands closed the fingers (slowly, 0.0177→0.0159, probably squeezing the handle). Also, opening from the closed state is ~7× slower in the target (dg 0.00012 vs 0.00082 per step). I'll now analyse same-sign command streaks (≥8 steps) in both environments and tabulate finger displacement over the streak as a function of starting opening and phase (before contact vs after), to characterise the gripper's effective speed/force in the target relative to training.

```python
def streaks(O,A,minlen=8):
    rows=[]
    for e in range(O.shape[0]):
        s=np.sign(A[e,:,7]); g=O[e,:,60]; d=np.linalg.norm(O[e,:,10:13],axis=1)
        t=0
        while t<499:
            t2=t
            while t2<499 and s[t2]==s[t]: t2+=1
            L=t2-t
            if L>=minlen:
                rows.append((e,t,L,s[t],g[t],g[min(t2,499)],d[t],np.abs(A[e,t:t2,7]).mean()))
            t=t2
    return pd.DataFrame(rows,columns=['ep','t','L','sign','g0','g1','d0','absa'])
R1=streaks(tr['obs'],tr['actions']); R2=streaks(tg['obs'],tg['actions'])
for nm,R in [('train',R1),('target',R2)]:
    R['dg_per_step']=(R['g1']-R['g0'])/R['L']
    R['far']=R['d0']>0.08
    print(nm); print(R.groupby(['sign','far']).agg(n=('L','size'),L=('L','mean'),g0=('g0','mean'),g1=('g1','mean'),dgps=('dg_per_step','mean'),absa=('absa','mean')).round(4))
```