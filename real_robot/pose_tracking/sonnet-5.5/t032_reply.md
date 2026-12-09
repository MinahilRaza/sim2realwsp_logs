HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz.

The training surrogate loses mostly on the speed criterion: it rings about 2-4 times too much on sh1, el0, el1 and wr0, because my second-order model misses small-signal behaviour on the shoulders (open-loop R² near zero or negative on sh0 and sh1). A reliable "no harm" check needs a better training joint model. I will identify a coupled linear model of the training joints (six joints, a few past steps of tracking error and reference increments) from the training data and validate it in free run on held-out rollouts.

```python
def build_arx(sel, na=3, nb=3, couple=True):
    X=[];Y=[]
    for i in sel:
        n=tr['length'][i]; r=tr['reference_q'][i,:n].astype(float); q=tr['arm_q'][i,:n].astype(float); e=q-r
        dr=np.diff(r,axis=0, prepend=r[:1])
        for k in range(max(na,nb), n):
            feats=np.concatenate([e[k-m] for m in range(1,na+1)]+[dr[k-m] for m in range(0,nb)]+[[1.0]])
            X.append(feats); Y.append(e[k])
    return np.array(X), np.array(Y)
def free_run(C, sel, na=3, nb=3, vel_from=None, a=0, b=400):
    errs=np.zeros(6); den=np.zeros(6); late=[[],[]]
    for i in sel:
        n=tr['length'][i]
        r=tr['reference_q'][i,:n].astype(float); q=tr['arm_q'][i,:n].astype(float); e=q-r; dr=np.diff(r,axis=0,prepend=r[:1])
        es=e.copy()
        for k in range(max(na,nb),n):
            feats=np.concatenate([es[k-m] for m in range(1,na+1)]+[dr[k-m] for m in range(0,nb)]+[[1.0]])
            es[k]=feats@C
        qs=es+r
        dq=np.diff(q,axis=0)/0.02; dqs=np.diff(qs,axis=0)/0.02
        errs+=((dq-dqs)**2).sum(0); den+=(dq**2).sum(0)
        if n>=400: late[0].append(dqs[349:399].std(0)); late[1].append(dq[349:399].std(0))
    return 1-errs/den, np.mean(late[0],0), np.mean(late[1],0)
for na,nb in [(2,2),(3,3),(4,4)]:
    X,Y=build_arx(range(0,100,2), na, nb)
    C,*_=np.linalg.lstsq(X,Y,rcond=None)
    r2,ls,lr=free_run(C, range(1,100,2), na, nb)
    print(na,nb,'held-out free-run vel R2', np.round(r2,3), '\n    late std sim', np.round(ls,3), 'rec', np.round(lr,3))
X,Y=build_arx(range(100),3,3); ARX,*_=np.linalg.lstsq(X,Y,rcond=None)
print(ARX.shape, np.sqrt(((X@ARX-Y)**2).mean(0)))
```