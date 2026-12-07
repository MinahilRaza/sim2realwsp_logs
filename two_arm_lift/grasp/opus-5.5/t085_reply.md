HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. The resulting slipping or off-centre grasp is what makes episodes fail.

The decomposition shows unit 17 is not an "actively approaching" unit. Across episodes it is almost a pure yaw code: correlation with relative yaw −0.92, h17 ≈ +1 at negative yaw and −0.98 (the hold value) at positive yaw. So the unit-17 term adds +0.2 only for negative-yaw episodes and nothing for positive yaw. The 202/31 term, by contrast, is nearly yaw-independent (0.30-0.36), and the uncorrected target lag is a uniform 7 steps. Best_3 therefore amounts to a yaw-dependent amplitude, which has no physical justification. Its apparent hover protection may just be a yaw confound. The physically right anticipation is a fixed time lead of about 6.5 steps, which in pre-activation units is 6.5 × the rate at which the a7 pre-activation rises. That rate is low in hover, where the descent is slow, and high in fast approaches. I will check whether hover episodes cluster in yaw. I will also look for h1 units whose pre-onset activation tracks this a7 rate (or approach speed) across episodes but not yaw, as a candidate gate. If such a unit exists, I can replace unit 17 with it. If not, a uniform 202/31 gate is the honest choice, with an amplitude set by trading off late against hover-early closes.

```python
# per-episode pre-onset features (orig policy, train env, train gripper)
feat=[]
Hm=[]
for e in range(100):
    if on[e] > 10:
        o = obs_tr[e]; t0 = on[e]
        p = pre_out(W_orig, o[t0-10:t0+1][None])[0,:,7]
        sl = np.polyfit(np.arange(7), p[-7:], 1)[0]
        dzv = o[t0,15]; vz = (o[t0-6,56]-o[t0,56])/6   # descent speed (positive=down)
        appr = (np.linalg.norm(o[t0-6,13:16])-np.linalg.norm(o[t0,13:16]))/6
        feat.append((e, yrel[e], sl, dzv, vz, appr, np.linalg.norm(o[t0,13:16])))
        Hm.append(policy_forward(W_orig, o[t0-6:t0])[4].mean(0))
feat=np.array(feat); Hm=np.array(Hm)
hov = (feat[:,3] < -0.015) & (feat[:,4] < 0.0012)
print('n eps', len(feat), 'hover-like (dz<-1.5cm at onset & descent<1.2mm/step):', hov.sum())
print('hover yaw:', np.sort(feat[hov,1]).round(0))
print('corr(slope, yaw)', np.corrcoef(feat[:,2],feat[:,1])[0,1].round(2), ' corr(slope, approach speed)', np.corrcoef(feat[:,2],feat[:,5])[0,1].round(2),
      ' corr(slope, descent)', np.corrcoef(feat[:,2],feat[:,4])[0,1].round(2))
print('slope median hover / non-hover', np.median(feat[hov,2]).round(3), np.median(feat[~hov,2]).round(3))
def cc(a,b): 
    a=a-a.mean(); b=b-b.mean(); return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-12)
c_sl = np.array([cc(Hm[:,u],feat[:,2]) for u in range(256)]); c_y = np.array([cc(Hm[:,u],feat[:,1]) for u in range(256)])
c_ap = np.array([cc(Hm[:,u],feat[:,5]) for u in range(256)])
hold_med = np.median(H[hold_all],0); appr_med = np.median(Hm,0)
order = np.argsort(-np.abs(c_sl))[:15]
print('unit | corr slope | corr approach | corr yaw | pre-onset med | hold med | W2[7,u]')
for u in order: print(u, c_sl[u].round(2), c_ap[u].round(2), c_y[u].round(2), appr_med[u].round(2), hold_med[u].round(2), W_orig['W2'][7,u].round(3))
print('unit17:', c_sl[17].round(2), c_ap[17].round(2), c_y[17].round(2), ' unit202:', c_sl[202].round(2), c_y[202].round(2), ' unit31:', c_sl[31].round(2), c_y[31].round(2))
```