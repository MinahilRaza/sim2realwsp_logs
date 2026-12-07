HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. This nearly doubles the low‑frequency gain from action to joint speed. Saturated reach commands overshoot the handle, and the slow joint‑1 regulation loop in the hold oscillates and drops the pot.

The network's reach direction (phi) is not clean enough for a reach‑only joint‑1 reduction. It is about 1.0 in the reach, but has std 0.19 and a 95th percentile of 0.49 in training holds, and a mean of 0.18 in target holds. Subtracting about 2·phi from z1 would inject ±0.4 of noise into the hold. A sharp gate on phi would be a hand‑designed gated controller, which I want to avoid. So joint 1 remains a trade‑off within the velocity‑based design: row scale s1 against governor strength K and knee v0.

I will compare several (s1, K, v0) settings with all other joints fixed as in G1. For each I measure:
- reach deviation in the target and training models;
- joint‑1 one‑step error per phase;
- joint‑1 low‑frequency gain relative to training (steady speed at z = 0.3);
- the worst discrete‑time closed‑loop pole.

I am looking for a setting that keeps the reach deviation near G1's 19 mm while bringing the hold gain closer to 1 than G1's 0.5, without a pole below about −0.8. If no setting does better than G1 on both, G1 stays.

```python
Eg1 = disc(50, ZTG0[1]); Et1 = disc(50, ZTR0[1]); gtg1 = 0.05*Eg1[1,2]/(1-Eg1[1,1]); gtr1 = 0.05*Et1[1,2]/(1-Et1[1,1])
def vss1(z, s1, K, v0, c=-1.93):
    fz = lambda vv: vv - gtg1*np.clip(s1*z + c*vv + (lim(vv, v0, K) if K > 0 else 0), -1, 1)
    return _br(fz, -1, 1)
def worst_pole(K, v0, c=-1.93):
    vs = np.linspace(0, 0.35, 200); slope = c - K*np.tanh(vs/v0)**2
    return (Eg1[1,1] + 0.05*Eg1[1,2]*slope).min()
rows_ = []
for s1, K, v0 in [(0.5,12,0.154),(0.6,12,0.154),(0.7,12,0.154),(0.6,10,0.13),(0.7,12,0.13),(0.851,12,0.13),(0.7,8,0.12),(0.6,8,0.154)]:
    sv_ = sG1.copy(); sv_[1] = s1; v0v = np.full(7, v0)
    fn = (lambda sv_, K, v0v: (lambda o: gact(o, sv_, cG1, [1], v0v, K=K)))(sv_, K, v0v)
    SOt,_ = sim_pj(fn, O0_all, ZTG0, ZR1)
    dev0 = np.linalg.norm(SOt[:,:,54:57]-REF2_O[:,:,54:57],axis=2).mean(0)*1000
    SOr,_ = sim_pj(fn, O0_all, ZTR0, ZR1); devr = np.linalg.norm(SOr[:,:,54:57]-REF2_O[:,:,54:57],axis=2).mean(0)*1000
    ac_ = fn(Otr); vc_ = Etg_pj[1,1]*v+Etg_pj[1,2]*0.05*ac_[:,0:7]; e1 = np.abs(vc_-vi)[:,1]
    lfg = vss1(0.3, s1, K, v0)/(gtr1*0.3)
    print('s1 %.3f K %2d v0 %.3f | TG dev@10/20/30/39 %5.1f %5.1f %5.1f %5.1f | TR dev@39 %5.1f | j1 1step reach %.1f grasp %.1f lift %.1f hold %.1f | LF gain %.2f | vss z=3 %.3f | pole %.2f' % (
        s1, K, v0, *dev0[[10,20,30,39]], devr[39], *[e1[m].mean()*1000 for m in ph.values()], lfg, vss1(3, s1, K, v0), worst_pole(K, v0)))
print('orig j1 1step', [round(float(np.abs(vo-vi)[:,1][m].mean()*1000),1) for m in ph.values()], 'LF gain orig %.2f' % (gtg1/gtr1))
```