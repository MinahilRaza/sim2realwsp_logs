HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

The surrogate and the record agree for the first dozen steps and then drift apart, with the surrogate ringing much harder. This is either an error in the surrogate's arm stepping or a timing detail (send phase, uneven step length) that the closed loop is very sensitive to. I will feed the recorded actions open-loop through the surrogate's own target command path to separate the two cases. If the joints then match, the arm stepping is correct and the closed-loop timing is what needs work.

```python
def sim_tg_openloop(i, phase=None, T=250, times=None, REALp=REAL):
    x = tlogs[i]; A = tg['actions'][i]
    tm = x['loop_t']-x['loop_t'][0] if times is None else times
    new = np.r_[False, np.diff(x['sent_t'])!=0]
    if phase is None:
        sendsteps = set(np.where(new)[0])
    else:
        sendsteps = set(range(phase, len(A), 5))
    dd,tt,ds = REALp
    des=x['filt'][0].copy(); rq=x['ref'][0].copy(); rv=x['refv'][0].copy()
    q=x['q'][0].copy(); v=x['qd'][0].copy()
    seg_t=0.0; seg_q=q.copy(); seg_v=v.copy(); seg_p=x['sent'][0].copy(); seg_D=0.2*ds; queue=[]; t=0.0
    out=[q.copy()]; outv=[v.copy()]
    for k in range(T-1):
        if k>0:
            raw = CENTER + np.clip(A[k,:6],-1,1)*HALF
            des = 0.5*des+0.5*raw
            rq,rv = ref_advance(rq,rv,np.clip(des,LOW,UP),0.02)
        if k in sendsteps:
            p,_ = ref_advance(rq,rv,np.clip(des,LOW,UP),0.2); queue.append((t+0.007+dd,p))
        tnew=tm[k+1]
        while t<tnew-1e-9:
            h=min(0.002,tnew-t)
            while queue and queue[0][0]<=t+1e-9:
                _,p=queue.pop(0); r,rvv=cubic(seg_q,seg_v,seg_p,seg_D,t-seg_t); seg_t,seg_q,seg_v,seg_p,seg_D=t,r,rvv,p,0.2*ds
            r,_=cubic(seg_q,seg_v,seg_p,seg_D,t+h-seg_t); al=1-np.exp(-h/max(tt,1e-4)); qn=q+al*(r-q); v=(qn-q)/h; q=qn; t+=h
        out.append(q.copy()); outv.append(v.copy())
    return np.array(out), np.array(outv)
for i in [0,1,2,3]:
    n=min(250,tg['length'][i])
    o,ov = sim_tg_openloop(i, T=n)
    r2 = 1-np.sum((ov-tlogs[i]['qd'][:n])[10:]**2,0)/np.sum(tlogs[i]['qd'][10:n]**2,0)
    o2,ov2 = sim_tg_openloop(i, T=n, times=np.arange(len(tg['actions'][i]))*0.0219)
    r22 = 1-np.sum((ov2-tlogs[i]['qd'][:n])[10:]**2,0)/np.sum(tlogs[i]['qd'][10:n]**2,0)
    print(i,'logged times: vel R2', np.round(r2,2), 'pos rmse', np.round(np.sqrt(np.mean((o-tlogs[i]['q'][:n])**2,0)),3))
    print(i,'uniform times: vel R2', np.round(r22,2))
# send-step timing statistics
dt_send=[]; dt_other=[]; offs=[]
for x in tlogs:
    new = np.r_[False, np.diff(x['sent_t'])!=0]
    d = np.diff(x['loop_t'])
    dt_send += list(d[new[:-1]]); dt_other += list(d[~new[:-1]])
    offs += list(x['sent_t'][new]-x['loop_t'][new])
print('dt after send step', np.mean(dt_send), np.median(dt_send), 'other', np.mean(dt_other), np.median(dt_other), 'send offset', np.mean(offs), np.median(offs))
```