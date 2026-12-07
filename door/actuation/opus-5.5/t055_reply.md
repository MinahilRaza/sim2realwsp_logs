HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50, critically damped) plus about 2 steps of action latency. The latency turns the policy's strong velocity/acceleration feedback into a lightly damped period-about-9 oscillation, and the halved stiffness halves the push and orientation-holding torque behind each action, so on harder door placements the hand tilts and the turn stalls before the latch.

The candidate comparison gives a clear picture. Values are the target turn-phase fast-mode modulus (median / 90th percentile); 1 or above means unstable.

| Candidate | Target turn | Target reach |
|---|---|---|
| Original | 0.90 / 0.98 | — |
| Gain √2 on all arm joints | 0.98 / 1.09 | — |
| Gain 2 on all arm joints | 1.07 / 1.17 | — |
| Velocity/acceleration inputs halved | 0.85 / 0.95 | 0.74 |
| Gain 2 on joints 0–3, 5 + velocity halved | 0.865 / 1.005 | 0.79 |

- **Gain alone destabilises the latency loop.** Even √2 pushes the 90th percentile above 1; gain 2 makes 75% of target turn states unstable.
- **Halving velocity input fixes damping in both environments.** It lowers the training turn mode to 0.72 as well.
- **The combined edit keeps the target loop near the original's margin.** It pushes joints 0 and 5 into saturation (77% and 80%), restoring push and wrist torque. The destabilising joints are 4 and 6, the wrist rotations, which is why they are left at gain 1.

Before settling, I want to test a fundamentally different latency fix that changes what the policy anticipates. I would feed the policy a 2-step-ahead prediction of its state from the measured velocity (and optionally acceleration), as a Smith-predictor-like correction. In the linear model this means adding τ·(position sensitivity) to the velocity pathway, with τ = 0.1 s. If the ideal predictor damps the target fast mode better than velocity halving, it is worth implementing in W0. If it worsens damping, velocity attenuation is the right latency-side component.

```python
def closed_loop_eigs2(Wd, o, phase, kp, kd, d, tau=0.0, use_acc=False):
    G = obs_grad(Wd, o)
    q = o[14:21]; Jk = JK[phase]
    Gq = G[:,14:21] + G[:,21:28]@np.diag(-np.sin(q)) + G[:,28:35]@np.diag(np.cos(q)) \
         + G[:,49:52]@Jk[0:3] - G[:,10:13]@Jk[0:3] - G[:,7:10]@Jk[0:3] + G[:,52:56]@Jk[3:7] + G[:,56:60]@Jk[7:11]
    Gv = G[:,35:42].copy(); Ga = G[:,42:49].copy()
    if tau:
        Gv2 = Gv + tau*Gq
        if use_acc: Ga = Ga + tau*Gv + 0.5*tau**2*Gq
        Gv = Gv2
    Phi, Gam = plant(kp, kd); n = 21 + 7*d
    def step(z):
        qq, vv, aa = z[:7], z[7:14], z[14:21]; pend = z[21:].reshape(d,7) if d>0 else None
        a = Gq@qq + Gv@vv + Ga@aa
        a_app = a if d==0 else pend[-1]
        u = qq + 0.05*a_app
        qn = Phi[0,0]*qq + Phi[0,1]*vv + Gam[0]*u; vn = Phi[1,0]*qq + Phi[1,1]*vv + Gam[1]*u
        an = kp*(u - qn) - kd*vn
        return np.concatenate([qn, vn, an] + ([np.concatenate([a[None], pend[:-1]]).ravel()] if d>0 else []))
    M = np.stack([step(e) for e in np.eye(n)], 1)
    lam = np.linalg.eigvals(M)
    ang = np.abs(np.angle(lam)); per = np.full(len(lam), np.inf); nz = ang>1e-6; per[nz] = 2*np.pi/ang[nz]
    k = np.argmax(np.where(per<20, np.abs(lam), -1))
    return np.abs(lam[k]), per[k]
for label, Wd, tau, ua in [('orig', CANDS['orig'], 0.0, False), ('pred v (tau=.1)', CANDS['orig'], 0.1, False),
                           ('pred v+acc (tau=.1)', CANDS['orig'], 0.1, True), ('pred v (tau=.05)', CANDS['orig'], 0.05, False),
                           ('k2(j0-3,5)+pred v', make_edit(np.array([2,2,2,2,1,2,1.])), 0.1, False)]:
    out=[]
    for ph in ('turn','reach'):
        kp, kd, d = PL['tg']; S = ST[(ph,'tg')][::2]
        r = np.array([closed_loop_eigs2(Wd, o, ph, kp, kd, d, tau, ua) for o in S])
        out.append(f'{ph} tg {np.median(r[:,0]):.3f}/{np.percentile(r[:,0],90):.3f} per {np.median(r[:,1]):4.1f}')
    print(f'{label:22s}', ' | '.join(out))
```