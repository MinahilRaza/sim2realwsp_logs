HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so the outer finger lands on top of the bar (or the inner finger on the rim) about 5 cm inward. The policy then pushes down harder than outward and stays stuck. A secondary effect: it holds the pot about 2.8 cm lower than in training.

Candidate E (B plus the height-window recovery drive) behaves as designed on recorded states:

| Check | Result |
|---|---|
| Gate, training | 0.000 everywhere |
| Gate, target stalls | 0.96 / 0.89 |
| Gate, target hold | 0.003 |
| Stall force, robot0 (down / out, mm/step) | -22 / +15 → -4.4 / +17.8 |
| Stall force, robot1 (down / out, mm/step) | -18 / +6.6 → +4.5 / +10.5 |
| Target hold height | +2.1 cm |
| Modelled target Pst | 0.29 / 0.36 → 0.26 / 0.25, no hovering |
| Modelled training crossings | unchanged |

Training actions change by a mean of 0.025, mostly from removing the six repurposed units.

The main remaining risk is hovering. A gripper that is correctly aligned but at rest 1-3.5 cm above the handle (for example just after freeing itself) could be held there if the drive outweighs the policy's own downward push. The free-motion model does not cover such states. I will collect recorded states from both environments in that situation: at rest, fingers open, true inward offset < 2 cm, 1-3.5 cm above. For each I'll compare the commanded vertical motion of the original policy with that of the policy plus the drive at amplitudes 1.0, 1.2 and 1.5. If the command with the drive stays clearly downward, there is no hover trap. If it turns upward, I'll lower the amplitude, at least for robot1.

```python
def rest_aligned_mask(D, dA, dB, r):
    O_ = D['obs']; d_ = dA if r==0 else dB
    inward = (-d_[...,1]) if r==0 else d_[...,1]
    hz = -O_[..., 15+3*r]
    eef_ = O_[..., 54+50*r:57+50*r]; sp = np.zeros(hz.shape); sp[:,1:] = np.linalg.norm(np.diff(eef_, axis=1), axis=-1)
    m_ = (sp<0.002)&(O_[...,65+50*r]>0.03)&(np.abs(inward)<0.02)&(hz>0.01)&(hz<0.035)
    m_[:, :10] = False
    return m_
for env, D, dA, dB in [('TR',tr,d0r,d1r),('TG',tg,d0t,d1t)]:
    for r in (0,1):
        m_ = rest_aligned_mask(D, dA, dB, r); n_ = m_.sum()
        if n_ < 5: print(env, r, 'n', n_); continue
        Ox = D['obs'][m_]; Ox = Ox[rng_.choice(len(Ox), min(120,len(Ox)), replace=False)]
        pc = preclip_all(orig, Ox); s_ = f'{env} r{r} n {n_} eps {np.unique(np.where(m_)[0]).size}:'
        for amp in [0.0, 1.0, 1.2, 1.5]:
            p2 = pc.copy(); p2[:, 8*r:8*r+7] += amp*UPS[r]; cw = cart_of(Ox, np.clip(p2,-1,1), r)
            s_ += f' a{amp}: z {cw[:,2].mean()*1000:+.1f} (frac>0 {np.mean(cw[:,2]>0):.2f})'
        print(s_)
```