HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle. It reaches bar height while the grip site is still about 4.5-6 cm inward, so the outer finger lands on top of the bar (or the inner finger on the rim), and the arm stays stuck. A secondary effect: it holds the pot about 2.8 cm lower than in training.

The last test was uninformative: with joints 1, 5 and 6 excluded, the remaining joints produce almost no vertical motion. Height during the approach is therefore controllable only through the saturated joints. Pre-empting the early descent would take a large override, and my closed-loop model is too coarse to trust for that.

The other lever is recovery from the stuck state. There the arm is at rest, so the velocity feed-forward that saturates the actions should be weak. A moderate upward and outward drive could then lift the outer finger off the bar and let it slide outward. I will extract recorded target states in which an arm is stalled near the bar: low gripper speed, horizontal distance > 3 cm, 0-3 cm above the bar, fingers open. For those states I'll report the pre-clip saturation and the commanded world motion, and how a deficit-gated drive changes the commanded vertical and radial motion. The recovery route is viable if those states are mostly unsaturated and amplitude ~1 flips the vertical command from down to up.

```python
print(inspect.signature(cmd_world)); 
def stalled_mask(D, r, t0=20, t1=300):
    O_ = D['obs']; g2 = O_[..., 13+3*r:16+3*r]
    dxy = np.linalg.norm(g2[..., :2], -1); zab = -g2[..., 2]
    eef_ = O_[..., 54+50*r:57+50*r]; sp = np.zeros(dxy.shape); sp[:,1:] = np.linalg.norm(np.diff(eef_, axis=1), axis=-1)
    gq_ = O_[..., 65+50*r]
    m_ = (dxy>0.03)&(zab>0)&(zab<0.03)&(sp<0.002)&(gq_>0.03)
    m_[:, :t0]=False; m_[:, t1:]=False
    return m_
for env, D in [('TG',tg),('TR',tr)]:
    for r in (0,1):
        m_ = stalled_mask(D, r); Ost = D['obs'][m_]
        if len(Ost)==0: print(env, r, 'none'); continue
        pc = preclip_all(orig, Ost)[:, 8*r:8*r+7]
        c0w = cmd_world(Ost, orig)[r]
        print(f'{env} r{r}: n {len(Ost)} eps {np.unique(np.where(m_)[0]).size}; mean|pre| {np.round(np.abs(pc).mean(0),2)} sat-frac {np.mean(np.abs(pc)>1):.2f}; cmd world mean {np.round(c0w.mean(0)*1000,2)} mm/step')
```