HYPOTHESIS: the target environment delays both joint and gripper commands, by about 2 control steps (possibly 2–3, i.e. around 0.1–0.15 s), so every action the policy outputs takes effect on a state it has not yet seen.

In the target, the joint response has no lag-0 or lag-1 term and appears at lags 2–3. The gripper fingers start moving at step 4 instead of step 2, and the gripper close command comes about 25 steps later. To pin down the delay, I'll compare the impulse responses of dq to a (train vs target) and test a possibly fractional delay. After that I'll look at how the failed target episodes go wrong.

```python
def impulse(c, n=12):
    # dq[t] = sum_k c[k] a[t-k] + b dq[t-1]; response to unit impulse
    K=len(c)-1; b=c[-1]; h=np.zeros(n); dqv=0
    for t in range(n):
        dqv = (c[t] if t<K else 0)+b*dqv; h[t]=dqv
    return h
H={}
for nm,dq,a in (("train",dq_tr,a_tr),("target",dq_g,a_g)):
    hs=[]
    for j in (0,2,4,5,6):
        c,_=lagfit(dq,a,j,K=6,t0=10); hs.append(impulse(c))
    H[nm]=np.mean(hs,0)
    print(nm,(H[nm]*1000).round(2))
# per-episode delay estimate: lag of max cross-corr between a (j=0,4,5,6 mean) and dq? use k fit of the train model
for k in (2,3):
    pass
# per-episode R2 for delay 2 and 3 using train pooled model
for k in (2,3):
    out=[]
    for e in range(20):
        r=[]
        for j in (0,4,5,6):
            X,y=build(dq_g[e:e+1],a_g[e:e+1],k,j); p=X@coef[j]; r.append(((y-p)**2).sum())
        out.append(sum(r))
    print("delay",k,"sse per ep",np.round(out,6))
# failure episodes
print("success per step summary (is_success sums):", tg['is_success'].sum(1))
for e in (1,2,4,15,18):
    d=np.linalg.norm(O_tg[e,:,7:10],axis=1)
    print("ep",e,"dist @t=50,100,150,200,300,400,499:",d[[50,100,150,200,300,400,499]].round(3),"cube z",O_tg[e,[100,150,200,300,499],2].round(3),"a7 mean per 100 steps",[A_tg[e,i:i+100,7].mean().round(2) for i in range(0,500,100)])
```