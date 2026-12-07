HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) destabilises the feedback loop mostly through joints 0, 2, 4 and 6. The resulting 7-14-step limit cycle wobbles the approach, triggers the gripper at random heights and opens it during hold.

The saved tensors match the specification to 1e-15: arm rows are scaled as stated, the gripper row differs by exactly 0.065, and the gripper sign flips in only ~2% of recorded states. One group of failures has not been examined yet, because run 4's output was cut. Seeds 23, 34, 44, 47 (and 37) lifted at step 118-128 and failed at the end. If they dropped the cube with the gripper opening, the instability explanation covers them. If the cube is still gripped but sags just below 0.84, they are a different failure that my edit would not address, and the resting-height margin (0.846-0.85) would matter. I look at the last cube heights, finger widths, slip and gripper commands around the loss. I also check the resting-height equilibrium (zero-velocity vz) for the edited weights.

```python
for s in (23,34,44,47,37,4,6):
    i=list(ta['seed']).index(s); h=P[i,:,2]>.84
    last=np.where(h)[0].max() if h.any() else -1
    print('seed',s,'succ',bool(ta['success'][i]),'lifted steps',h.sum(),'last lifted step',last)
    t=np.arange(max(last-14,0),min(last+10,499),2)
    print('   around loss: cube z mm',np.round(1e3*(P[i,t,2]-.8)).astype(int),'fw mm',np.round(1e3*fw(P[i,t])).astype(int),'cmd',np.round(B[i,t,7],1))
    tt=np.arange(140,500,24); print('   z over time mm',np.round(1e3*(P[i,tt,2]-.8)).astype(int),'\n   fw mm        ',np.round(1e3*fw(P[i,tt])).astype(int),'\n   grip2cube z  ',np.round(1e3*P[i,tt,9]).astype(int),'\n   grip2cube y  ',np.round(1e3*P[i,tt,8]).astype(int))
# neg-command runs while held: longest run of cmd<0 (delay-shifted irrelevant) train vs target
def runs(Ob,Ac):
    L=[]
    for e in range(Ob.shape[0]):
        n=0
        for t in range(500):
            if Ob[e,t,2]>.84 and Ac[e,t,7]<0: n+=1
            else:
                if n: L.append(n)
                n=0
    return np.array(L)
for nm,Ob,Ac in [('train',O,A),('target',P,B)]:
    L=runs(Ob,Ac); print(nm,'open-command runs while held: n',len(L),'mean len %.2f'%L.mean(),'p90',np.percentile(L,90),'max',L.max(),'share of runs >=3: %.2f'%(L>=3).mean())
print('mean rest height of cube, last 100 steps: train successes %.4f, target successes %.4f ; min over episodes %.4f / %.4f'%(O[ta['success'].astype(bool)][:,400:,2].mean(),P[ta['success'].astype(bool)][:,400:,2].mean(),O[ta['success'].astype(bool)][:,400:,2].mean(1).min(),P[ta['success'].astype(bool)][:,400:,2].mean(1).min()))
```