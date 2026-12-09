HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag, and the standing misses from position-error feedback that is too weak with the body frozen.

On 200 newly generated goals and start poses, the original policy succeeds 9 times in the target surrogate and 151 times in the training surrogate. The low-pass edit with error gain 1.5 reaches 179 and 175, so on unseen goals it fixes the oscillation and also improves accuracy. Near-body cases stay at the original level up to 1.5, start to rise at 1.6-1.75, and 2.0 breaks, so 1.4-1.5 is the sensible range. Two checks remain: whether the two training rollouts that come closer to the body are worse than what successful recorded rollouts already do, and why goal 0 still misses (whether a straight-arm solution exists within limits and how far the policy's joints are from it).

```python
succ_cr = cr[tr['success']]
print('recorded SUCCESS rollouts clearance pct', np.round(np.percentile(succ_cr,[0,1,3,5,10]),3), 'count<-0.04:', (succ_cr<-0.04).sum(), 'count<-0.06:', (succ_cr<-0.06).sum())
for i in [54,76]:
    o=res_t['D+err1.5'][1]; oo=res_t['original'][1]
    for lab,x in [('orig',oo),('edit',o)]:
        P=chain_points(x['Q'][:,i:i+1])[:,0]
        d=np.abs(P)-BOXH; sd=np.linalg.norm(np.maximum(d,0),axis=-1)+np.minimum(d.max(-1),0)
        t_,pt=np.unravel_index(np.argmin(sd),sd.shape)
        print(i,lab,'min',round(float(sd.min()),3),'t',t_*0.02,'point',['tip','wrist','wr-tip','el1','elbow','elbow-el1','el1-wr'][pt],np.round(P[t_,pt],2),'goal',np.round(init_tr['tgt'][i],2),'start q',np.round(init_tr['q'][i],2),'succ',score_tr(x)[i], 'rec', tr['success'][i])
# goal 0 inverse kinematics
g0=tg['obs'][0,0,OBS_FIELDS['hist5_target_b']].astype(float)
def ik_res(q, g): return fk_batch(np.append(q,0.0)[None])[0]-g
rng2=np.random.default_rng(1); sols=[]
q_pol=res_t['original'][1]['Q'][-1,0]
for trial in range(40):
    x0 = q_pol if trial==0 else rng2.uniform(LOW,UP)
    s=least_squares(ik_res, x0, args=(g0,), bounds=(LOW,UP))
    if np.linalg.norm(s.fun)<1e-3: sols.append(s.x)
print('goal0 target_b',np.round(g0,3),'IK solutions', len(sols))
if sols:
    S_=np.array(sols); d_=np.linalg.norm(S_-q_pol,axis=1); print('closest IK to policy pose', np.round(S_[np.argmin(d_)],3), '\n policy settle pose', np.round(q_pol,3))
for lab,W in [('original',W0orig),('D+err1.5',E15)]:
    o=simulate_tr(W, noise=0.0); w=slice(350,400)
    print(lab,'goal0 settle q', np.round(o['Q'][w,0].mean(0),3),'act', np.round(o['A'][w,0].mean(0),3),'d', np.round(o['D'][w,0].mean(),3))
# min distance over arm configs when keeping wrist roll / forearm roll as policy does
def ik_res_fixed(p, g, base):
    q=base.copy(); q[[0,1,2,4]]=p; return fk_batch(np.append(q,0)[None])[0]-g
base=q_pol.copy()
s=least_squares(ik_res_fixed, base[[0,1,2,4]], args=(g0,base), bounds=(LOW[[0,1,2,4]],UP[[0,1,2,4]]))
print('with el1,wr1 as policy: best d', np.linalg.norm(s.fun), 'q(sh0,sh1,el0,wr0)', np.round(s.x,3))
```