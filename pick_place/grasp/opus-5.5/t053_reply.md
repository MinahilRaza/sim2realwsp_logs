HYPOTHESIS: The target gripper ramps about 3x slower in both directions. In the original policy the slowly closing fingers look nearly stopped, so lift initiation competes with closing at more steps. Once a lift starts during closing it sustains itself through the joint-velocity feedback, and the grasp is missed.

Run 51 shows Fix A restores training-like per-step behaviour during closing. Mean intended dz is -22.4 mm/step, against -22.3 in training and -15.9 for the original policy in the target. The fraction of pre-lift closing states that command a lift falls from 7% to 4%, against 5% in training. But closing lasts about 19 steps in the target against 12 in training. Even with a training-like per-step lift probability, a slow closure gives more chances for a premature lift. Once lifting, Fix A reverses it in only 25% of states.

So the decisive question is what happens at the lift-initiation steps. I will find, in each target episode, the first sustained lift during finger closing before grasp. For those steps I'll show dz for k = 1, 2, 3.05 and 4. Fix A is robust if it holds (dz<0) at most initiation steps for k in roughly 2-4, not just at 3.05. If some episodes still initiate lift under all k, their features (width, gripper velocity) should show a second trigger that Fix A does not address.

```python
Wk = {}
for k in [1.0, 2.0, 3.05, 4.0]:
    W0k_, b0k_ = make_qvel_scaled(k)
    Wd = dict(Wo); Wd['W0']=W0k_; Wd['b0']=b0k_; Wk[k]=Wd
rows=[]
for e,s in enumerate(seeds_tg):
    o=tg['obs'][e]; ph=tg['phases'][e]
    w=o[:,60]-o[:,61]; v=o[:,62]-o[:,63]; vz=vz_tg[e]
    # first lift initiation while fingers closing and not grasped
    ini=None
    for t in range(1,480):
        if v[t]<-0.01 and w[t]>0.045 and not ph[t,1] and (vz[t+1:t+4]>0.5).all():
            ini=t; break
    if ini is None: rows.append((s,None)); continue
    q=o[ini-2:ini+1,14:21].astype(np.float64); Jb=jac_batch(q)
    res={}
    for k,Wd in Wk.items():
        a=acts(Wd,o[ini-2:ini+1]); res[k]=np.round(np.einsum('nij,nj->ni',Jb,0.05*np.clip(a[:,:7],-1,1))[:,2]*1000,1).tolist()
    rows.append((s,ini,round(float(w[ini]),4),round(float(v[ini]),4),bool(tg['success'][e]),res))
for r in rows: print(r)
```