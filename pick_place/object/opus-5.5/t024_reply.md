HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's dip-and-close grasp depth is set by absolute arm height, so its first closure lands on or above the short carton's top, and recovery through slow retries often fails.

The fitted kinematic pieces reproduce a recorded observation from the recorded joint states to 0.1 mm or 0.0006 in every field except joint_acc (0.17 rad/s² off, against a 0.5-1 sd). The joint response on the approach is q steps = c1·0.05a + c2·(previous step), with c1 ≈ 0.05 and c2 ≈ 0.6-0.7, and the fingers follow the integrator target at a rate of 0.28 per step. Now I'll assemble the closed-loop approach rollout and validate it: start 25 steps before the recorded first closure (opening < 6 cm), roll 40 steps with the original policy and a static carton, and compare predicted against recorded closure step and hand height at closure. I'll also check whether the gripper target uses the integrator before or after the current action. If the closure steps agree within about ±3 and the heights within about ±5 mm over 30+ training episodes, I'll trust the model for comparing edits.

```python
def g_fit(shift):
    xs=[];ys=[]
    for e in range(0,100,3):
        o=tr['obs'][e]; a=tr['actions'][e]; g=o[:,60]-o[:,61]; tc=np.argmax((g<0.06)&(np.arange(500)>30))
        if tc<40: continue
        c=grip_integrator(a[:,7],0.0); ts=np.arange(5,tc)
        xs.append(0.04*(1-c[ts+shift])-g[ts]); ys.append(g[ts+1]-g[ts])
    x=np.concatenate(xs); y=np.concatenate(ys); k=np.dot(x,y)/np.dot(x,x); r=y-k*x; return k, 1-r.var()/y.var()
print('grip target before action', g_fit(0), 'after action', g_fit(1))
def rollout(W, o_hist, a_hist, t0, N, milk_pos=None, milk_quat=None, shift=0):
    """o_hist: recorded obs [500,64]; a_hist: recorded actions; start from state at t0."""
    o_t=o_hist[t0].copy(); q=o_hist[t0,14:21].copy(); qprev=o_hist[t0-1,14:21].copy()
    jv_prev=o_hist[t0,35:42].copy()
    c=grip_integrator(a_hist[:t0,7],0.0)[-1]; g=o_hist[t0,60]-o_hist[t0,61]
    mp=o_hist[t0,7:10] if milk_pos is None else milk_pos; mq=o_hist[t0,10:14] if milk_quat is None else milk_quat
    Z=[];GO=[];A=[]
    for k in range(N):
        a=policy_act(W, o_t[None])[0]; A.append(a); Z.append(o_t[51]); GO.append(g)
        cn=np.clip(c+0.2*np.sign(a[7]),-1,1)
        gt=0.04*(1-(cn if shift else c)); gn=g+kg*(gt-g)
        qn=q+CQ[:,0]*0.05*a[:7]+CQ[:,1]*(q-qprev)
        o_n=synth_obs(o_t, qn, q, qprev, o_t[35:42], gn, g, mp, mq)
        qprev,q,c,g,o_t=q,qn,cn,gn,o_n
    return np.array(Z),np.array(GO),np.array(A)
res=[]
for e in range(0,100,2):
    o=tr['obs'][e]; a=tr['actions'][e]; g=o[:,60]-o[:,61]; tc=np.argmax((g<0.06)&(np.arange(500)>30))
    if tc<40: continue
    Z,GO,A=rollout(W_orig,o,a,tc-25,40)
    k=np.argmax(GO<0.06); 
    res.append((e,tc,tc-25+k if k>0 else -1,o[tc,51],Z[k] if k>0 else np.nan, o[tc,51]-o[tc,9]))
res=np.array(res); ok=res[:,2]>0
print('n',len(res),'predicted closure found',ok.mean())
print('step err mean %.2f sd %.2f'%((res[ok,2]-res[ok,1]).mean(),(res[ok,2]-res[ok,1]).std()), ' height err mean %.4f sd %.4f'%((res[ok,4]-res[ok,3]).mean(),(res[ok,4]-res[ok,3]).std()))
print(np.round(res[:12],4))
```