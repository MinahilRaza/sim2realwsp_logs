HYPOTHESIS: Robot0's gripper is physically weaker or slower in the target environment (lower actuator gain, lower force limit or more finger damping), so it closes late and holds its handle less firmly, while robot1 and the arms are unchanged.

The traces confirm the difference is specific to robot0's fingers. With the same saturated command a7 = -1 from step 0 (seed 65), robot0's fingers open about 0.0015 m/step in the target versus about 0.0035 m/step in training. Robot1's fingers move identically in both environments. Several failures happen after the pot is up, which suggests a weaker grip and not just a delay. The possible causes predict different velocity profiles. A lower force limit gives a velocity plateau that does not depend on position error. A lower gain gives velocity proportional to error. More damping makes the fingers slow but does not reduce static grip. So I will compare the distribution of finger velocities and the speed at the full ±1 command for robot0 and robot1 in both environments.

```python
def gstats(obs, act, qs, vs, ai):
    q = obs[:,:,qs]; v = obs[:,:,vs]; a = act[:,:,ai]
    vabs = np.abs(v[...,0])
    return dict(max_v=np.percentile(vabs,[50,90,99,100]).round(4),
                open_max_q=np.percentile(q[...,0],[99,100]).round(4),
                min_q=np.percentile(q[...,0],[0,1]).round(4))
for nm,d in [('train',tr),('target',tg)]:
    print(nm,'r0',gstats(d['obs'],d['actions'],slice(65,67),slice(67,69),7))
    print(nm,'r1',gstats(d['obs'],d['actions'],slice(115,117),slice(117,119),15))
# opening speed at start (all eps start ~0.021 and many have a<0 early); velocity hist vs finger position during opening with a=-1 for several steps
def speed_profile(d, qi, vi, ai, eps):
    out=[]
    for e in eps:
        a=d['actions'][e,:,ai]; q=d['obs'][e,:,qi]; v=d['obs'][e,:,vi]
        for t in range(3,499):
            if (a[t-3:t+1]<-0.0).all():
                out.append((q[t], v[t], q[t+1]-q[t]))
    return np.array(out)
for nm,d,eps in [('train',tr,seeds),('target',tg,range(20))]:
    for r,(qi,vi,ai) in enumerate([(65,67,7),(115,117,15)]):
        sp = speed_profile(d,qi,vi,ai,eps)
        bins=[0.0,0.01,0.02,0.025,0.03,0.035,0.038,0.041]
        idx=np.digitize(sp[:,0],bins)
        print(nm,'robot',r,'opening dq/step by q bin:', [ (bins[k-1], round(float(np.median(sp[idx==k,2])),4), int((idx==k).sum())) for k in range(1,len(bins)) if (idx==k).sum()>3])
```