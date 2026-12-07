HYPOTHESIS: robot0's joint damping is halved in the target environment. The policy's own feedback loop (it reads robot0's joint positions and velocities and re-commands every 50 ms) has lost stability margin as a result, so robot0 develops sustained oscillations during grasp and hold, not only overshoot in the initial reach.

Saturated commands (|pre| > 1.5) are not limited to the initial swing. They occur in 15–22% of robot0 joint-steps in steps 20–150 and in 6–10% later, and the V1/V2 gap persists in every window. So with an additive correction alone, saturated phases will still play out faster than intended. Before designing around saturation, I want to know whether the target failures come from a closed-loop oscillation (instability of policy plus plant) or just from faster transients. The two need different emphasis: damping fixes the former, speed limiting the latter. I will look at the spectrum of robot0's joint velocities and actions in the hold window (steps 150–500) in training vs target. I will also measure how often robot0's actions flip sign between consecutive steps, a signature of a discrete-time limit cycle. A clear oscillation peak and frequent sign flips in the target but not in training would confirm the instability explanation, and then restoring damping in the unsaturated range (what A achieves) is the essential part.

```python
def spectrum(d, sl, t0=150, t1=500):
    x = d['obs'][:, t0:t1, sl] if isinstance(sl, slice) else None
    x = x - x.mean(1, keepdims=True)
    F_ = np.abs(np.fft.rfft(x, axis=1))**2
    f = np.fft.rfftfreq(t1-t0, d=0.05)
    return f, F_.mean((0,2))
for name,d in [('train',tr),('target',tg)]:
    f, Pv = spectrum(d, slice(40,47)); f, Pv1 = spectrum(d, slice(90,97))
    bands = [(0,0.5),(0.5,1.5),(1.5,3),(3,5),(5,7),(7,10.01)]
    print(name, 'robot0 vel power by band (Hz):', [round(float(Pv[(f>=a)&(f<b)].sum()),2) for a,b in bands], ' peak f=%.2f' % f[1+np.argmax(Pv[1:])])
    print(name, 'robot1 vel power by band (Hz):', [round(float(Pv1[(f>=a)&(f<b)].sum()),2) for a,b in bands], ' peak f=%.2f' % f[1+np.argmax(Pv1[1:])])
    a = d['actions'][:, 150:, 0:7]; a1 = d['actions'][:, 150:, 8:15]
    flips = (np.sign(a[:,1:]) != np.sign(a[:,:-1])).mean(); flips1 = (np.sign(a1[:,1:]) != np.sign(a1[:,:-1])).mean()
    print(name, 'action sign-flip rate steps 150-500 robot0 %.3f robot1 %.3f' % (flips, flips1))
# per-episode robot0 oscillation in target: high-band (>3Hz) power vs success
for e in range(20):
    x = tg['obs'][e,150:,40:47]; x = x-x.mean(0); P = np.abs(np.fft.rfft(x,axis=0))**2; f = np.fft.rfftfreq(350,0.05)
    xt = tr['obs'][e,150:,40:47]; xt = xt-xt.mean(0); Pt = np.abs(np.fft.rfft(xt,axis=0))**2
    print('seed %2d %s  target >3Hz %.2f  1.5-3Hz %.2f  <1.5Hz %.2f | train >3Hz %.2f 1.5-3Hz %.2f' % (e, 'S' if tg['success'][e] else 'F', P[f>3].sum(), P[(f>1.5)&(f<=3)].sum(), P[(f>0)&(f<=1.5)].sum(), Pt[f>3].sum(), Pt[(f>1.5)&(f<=3)].sum()))
```