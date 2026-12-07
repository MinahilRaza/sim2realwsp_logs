HYPOTHESIS: The target cubes are ~0.25 cm larger per half-side and ~1.6x heavier, so (1) wider/asymmetric finger readings while holding feed an untrained common-mode finger direction that suppresses the lift command and, with the heavier payload and lower hang of the cube, let the held cube sag below 0.84 m, and (2) the policy's deterministic lateral offset along the finger axis (up to ~1.5 cm) that an 8 cm opening tolerated for 4.2 cm cubes now causes top collisions for 4.9 cm rotated cubes.

The per-phase summary is consistent with the design of F: hidden saturation unchanged (|h0|>0.99: 0.006 -> 0.007), output clipping 0.126 -> 0.13, descent vz unchanged, hover vz command raised (+0.0013 -> +0.0101 in the joint-target proxy, i.e. the 1 cm higher set point of edit D), approach vy on the recorded (orig-settled) states shifts by ~+0.02, which is the high-gain re-centring toward the 4.4 mm perceived cube shift, and hover lateral stiffness is still restoring (-0.010/cm vs -0.019/cm originally, equilibrium within 0.3 cm). The one quantity that moved in a direction I have not fully bounded is the hover a7 mean (0.56 -> 0.42 train, 0.47 -> 0.37 target): the gripper target integrates sign(a7) at ~0.2/step (re-open blocks in the data are exactly 10 steps), so what matters is the length of consecutive a7<0 runs while holding: for a 4.9 cm cube the finger target only opens past the cube after >6 consecutive opening steps, and the grip force drops in proportion before that. I will compute the run-length distribution of a7<0 in hover for orig vs F on the recorded hover states and on self-consistent states (arm/cube 1 cm higher, as F will hold them); if the longest runs stay short (<=3-4) and comparable to the original, F is safe to submit.

```python
def shift_up(o, dz):
    o2 = o.copy(); o2[...,2]+=dz; o2[...,47]+=dz
    dqv = Jp@np.array([0,0,dz]); o2[...,10:17]+=dqv; o2[...,17:24]=np.cos(o2[...,10:17]); o2[...,24:31]=np.sin(o2[...,10:17])
    return o2
def runlens(neg):  # neg: bool array over time; returns list of run lengths of True
    out=[]; c=0
    for v in neg:
        if v: c+=1
        else:
            if c>0: out.append(c); c=0
    if c>0: out.append(c)
    return out
for name,o,a in [('train',otr,atr),('target',otg,atg)]:
    ph = phase(o,a)
    for lab,W,dz in [('orig',W_orig,0.0),('F recorded',W_b3,0.0),('F +1cm',W_b3,0.01)]:
        A = acts(W, shift_up(o,dz) if dz else o)
        allruns=[]; fr=[]; maxrun=[]
        for ep in range(o.shape[0]):
            m = ph[ep]=='hover'
            if m.sum()<50: continue
            neg = (A[ep,:,7]<0)&m
            r = runlens(neg[m]); allruns+=r; fr.append(neg[m].mean()); maxrun.append(max(r) if r else 0)
        allruns=np.array(allruns); maxrun=np.array(maxrun)
        print(f'{name:6s} {lab:11s}: hover a7<0 frac mean {np.mean(fr):.3f} max {np.max(fr):.3f} | runs: n={len(allruns)} mean {allruns.mean():.2f} p95 {np.percentile(allruns,95):.0f} max {allruns.max()} | eps with max run>=5: {(maxrun>=5).sum()}/{len(maxrun)} >=7: {(maxrun>=7).sum()}')
```