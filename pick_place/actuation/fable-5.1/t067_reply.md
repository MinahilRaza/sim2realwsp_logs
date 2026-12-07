HYPOTHESIS: the policy reads the task phase and gripper timing from joint-velocity patterns; the target's 2-step action delay and ~0.72× arm speed make these readings out-of-distribution, causing premature closes (toppling/corner grasps) and, in some carries, a release before the carton's x has entered the compartment.

Ep 13 shows a second manifestation: during the carry the base joint is commanded at +1 for 33 steps but turns at only 0.115 rad/s, so when the policy releases (carton y≈0.13–0.15, as in training) the carton is still at x≈0.15–0.17, outside the compartment (training: x≈0.085–0.108 at release); the velocity rescale leaves this release decision unchanged (sign agreement 1.0). I will now attribute the release decision itself: swap input groups between the releasing state (ep 13, t=228) and the preceding holding state (t=213), and more generally measure the sensitivity of the gripper pre-activation in carry states to milk/eef position vs joint velocity vs joint position. If the release is triggered by position (carton/eef y), the fix is geometric; if it is triggered by a velocity pattern, the velocity rescale might be tuned; if by joint configuration, I need to judge whether it is worth addressing at all (it concerns ~1 of 20 episodes).

```python
xt=normalize(tg['obs'][13,228]); xh=normalize(tg['obs'][13,213])
pt,ph_,out=swap_attr(xt,xh,W)   # start from release state, swap in holding-state groups
print(f'release state pre7 {pt:+.2f}, holding state pre7 {ph_:+.2f}; swap-in-holding effects:', {g[:10]:round(float(v),2) for g,v in out.items() if abs(v)>0.2})
pt2,ph2,out2=swap_attr(xh,xt,W)
print('reverse (holding state with release-state groups):', {g[:10]:round(float(v),2) for g,v in out2.items() if abs(v)>0.2})
# sensitivity of pre7 in carry states (training) per group, and where the carton/eef is at release in training
Xc=normalize(tr['obs'][lab_tr==3][::2]); base=fwd_x(Xc)[:,7]; S7=np.zeros(64)
for j in range(64):
    xp=Xc.copy(); xp[:,j]+=0.1; S7[j]=np.abs(fwd_x(xp)[:,7]-base).mean()/0.1
print('carry-state sensitivity of pre7 per group:', {k:round(float(S7[v].sum()),2) for k,v in OBS_FIELDS.items()})
rel=[]
for e in range(100):
    tc=tr['phase_first_step'][e,3]
    if tc<0: continue
    k=np.where(tr['actions'][e,tc:,7]<0)[0]
    if len(k): t=tc+k[0]; rel.append((tr['obs'][e,t,mp][0],tr['obs'][e,t,mp][1],tr['obs'][e,t,ep_pos][0],tr['obs'][e,t,ep_pos][1]))
rel=np.array(rel); print('train release: carton x median/10/90', np.round(np.percentile(rel[:,0],[50,10,90]),3), ' carton y', np.round(np.percentile(rel[:,1],[50,10,90]),3))
# in training, at release how often is x>0.10 (outside) and did those episodes succeed?
```