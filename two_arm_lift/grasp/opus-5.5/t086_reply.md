HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. The resulting slipping or off-centre grasp is what makes episodes fail.

Hover does not show up at the policy's own close onset: only 1 of 97 episodes is high and slow at onset. So the hover risk concerns earlier states, which the anticipation offset can trigger before the policy would close by itself. Across episodes, the a7 ramp rate is mildly yaw-linked (r = 0.3), and most units that track it are yaw-coded too. A few (252, 153, 131) are not. Instead of guessing, I will redo the evaluation per episode with an explicit hover definition. An episode counts as hover if, before its original onset, it has at least 5 open-gripper steps within 5 cm of the handle, more than 1.5 cm above it, and descending under 1.2 mm/step. For each candidate I tabulate late / early-high / good against yaw sign and hover status. The candidates are the original, best_3, and the uniform 202/31 gate at 0.35, 0.45 and 0.5. I will also rank h1 units that separate hover states from active-approach states but do not correlate with yaw, as possible replacements for unit 17. If hover episodes are spread over all yaws, then best_3's hover protection is partly a yaw accident and needs a cleaner gate.

```python
def per_ep(Wd, r=rg, a=ag, thr=0.025, hthr=0.005):
    gs,_ = sim_gripper(Wd, obs_tr, r, a); tc = first_below(gs,thr,5)
    ok = (tc>=0)&(tm_tr>=0); early=np.zeros(100,bool); late=np.zeros(100,bool)
    for e in np.where(ok)[0]:
        h = obs_tr[e,tc[e],56]-ezmin_tr[e]; dt = tc[e]-tm_tr[e]
        early[e] = (dt<0)&(h>hthr); late[e] = (dt>0)&(h>hthr)
    return early, late, ok, tc
# hover episodes
hov_ep = np.zeros(100,bool); hov_states=[]; act_states=[]
for e in range(100):
    o=obs_tr[e]; t0=on[e] if on[e]>0 else 0
    d0n=np.linalg.norm(o[:,13:16],axis=1); g=o[:,65]-o[:,66]; vz=np.r_[0,-(np.diff(o[:,56]))]
    m=np.zeros(500,bool); m[:t0]=True
    hs = m&(d0n<0.05)&(o[:,15]<-0.015)&(np.abs(vz)<0.0012)&(g>0.07)
    if hs.sum()>=5: hov_ep[e]=True; hov_states+= [o[t] for t in np.where(hs)[0]]
    elif t0>8: act_states += [o[t] for t in range(t0-6,t0)]
hov_states=np.array(hov_states); act_states=np.array(act_states)
print('hover episodes:', hov_ep.sum(), ' yaw of hover eps:', np.sort(yrel[hov_ep]).round(0))
cands_ = {'orig':W_orig, 'best3':Wc3, 'F1g.35':two_term(0.35,17,0), 'F1g.45':two_term(0.45,17,0), 'F1g.50':two_term(0.5,17,0)}
for nm,Wd in cands_.items():
    ea,la,ok,_ = per_ep(Wd)
    s = f'{nm:7s} all: late {la[ok].mean():.2f} early {ea[ok].mean():.2f} |'
    for lab,msk in [('yaw<0',yrel<0),('yaw>0',yrel>=0),('hover',hov_ep),('nonhov',~hov_ep)]:
        mm=msk&ok; s+=f' {lab}: L{la[mm].mean():.2f} E{ea[mm].mean():.2f} |'
    print(s)
# units separating hover vs active approach, and yaw-independence
Hh = policy_forward(W_orig, hov_states)[4]; Ha = policy_forward(W_orig, act_states)[4]
dp = (Ha.mean(0)-Hh.mean(0))/np.sqrt(0.5*(Ha.var(0)+Hh.var(0))+1e-6)
cy = np.array([cc(Hm[:,u],feat[:,1]) for u in range(256)])
ordr = np.argsort(-np.abs(dp))
print('unit | dprime act-hover | act med | hover med | hold med | corr yaw (pre-onset, per ep)')
for u in [u for u in ordr if abs(cy[u])<0.3][:12]: print(u, dp[u].round(2), np.median(Ha[:,u]).round(2), np.median(Hh[:,u]).round(2), hold_med[u].round(2), cy[u].round(2))
print('unit17 dprime', dp[17].round(2), ' 202', dp[202].round(2), ' 31', dp[31].round(2))
```