HYPOTHESIS: There is a 2-step (100 ms) latency between the policy's decision and its effect on the arm, either as an action delay or a stale observation; the reactive policy was never trained for it, so it overshoots and oscillates, approaches slowly, and lifts and holds poorly.

The longer lag fit confirms a clean 2-step shift. In training, joint motion responds at lag 0 (+2.5e-3) and lag 2 (-1.4e-3). In the target, lags 0-1 are about 0 and the same shape appears at lags 2 (+1.3e-3) and 4 (-0.8e-3), on all 7 joints. The gripper fit was uninformative because the finger response saturates, so I'll test the gripper separately. A delayed action (s[t+1] = f(s[t], a[t-2])) and a stale observation (o[t] = s[t-2]) produce identical observation-action logs. The rewards, however, are computed from the true state after each step, so they separate the two: if reward[t] matches the reach term computed from o[t+1], the observation is fresh and the action is delayed; if it matches o[t+3], the observation is stale. I'll also time the finger response to gripper sign switches, and compare joint velocity during long saturated-action stretches to see whether, beyond the delay, the gain is also reduced (the lag-2 coefficient is about half the training value).

```python
def reward_offset_test(d, eps, ks=range(-1,6)):
    res={}
    for k in ks:
        errs=[]
        for e in eps:
            o=d['obs'][e]; r=d['rewards'][e]
            T=500
            for t in range(max(0,-k), T-max(k,0)):
                if o[min(T-1,t+k),2] > 0.835: continue
                dist=np.linalg.norm(o[t+k,7:10]) if 0<=t+k<T else None
                reach=1-np.tanh(10*dist)
                resid=r[t]*2.25-reach
                errs.append(min(abs(resid),abs(resid-0.25)))
        res[k]=np.mean(errs)
    return res
print('train reward-vs-obs offset MAE', {k:round(v,5) for k,v in reward_offset_test(tr, range(10)).items()})
print('target reward-vs-obs offset MAE', {k:round(v,5) for k,v in reward_offset_test(tg, range(10)).items()})
# is_success vs cube z at offset
for name,d,eps in [('train',tr,range(20)),('target',tg,range(20))]:
    out={}
    for k in range(0,5):
        agree=[]
        for e in eps:
            z=d['obs'][e][:,2]; s=d['is_success'][e]
            for t in range(0,500-k):
                agree.append((z[t+k]>0.84)==bool(s[t]))
        out[k]=round(1-np.mean(agree),5)
    print(name,'is_success mismatch vs z[t+k]', out)
```