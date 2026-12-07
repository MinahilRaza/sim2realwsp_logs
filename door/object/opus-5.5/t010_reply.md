HYPOTHESIS: The target handle has a restoring torque, a spring toward its rest angle that training lacks. At the policy's training-level push the handle stalls near 0.9–1.0 rad, the eef drifts ~5 cm off the handle, and the latch is never fully released.

The released handle in the target does not snap back. It creeps back at ~0.003–0.01 rad/step, which looks like a strongly damped restoring torque. In training, a handle left near the gripper (ep 11) holds 0.78 rad for 250 steps. The target failures all show the same pattern: handle stalls at 0.73–1.07 rad, d grows to ~0.055 m, and the fingers close to ~0.01 m. Training ep 9 also showed the handle can go negative (to −0.25 rad) under contact, while at first contact the target handle didn't move at all.

I'll compare handle angle ranges (min/max) and, in the turning phase, the handle's angular velocity per unit of arm push. Push is estimated as the tracking error (0.05·a − Δq), proportional to controller torque, binned by handle angle. If the target needs more push for the same turning rate, and the gap grows with angle, that confirms a stiffness spring; a constant gap would point to friction.

```python
for name,O in [('tr',O_tr),('tg',O_tg)]:
    hq=O[...,13]; print(name,'min hq',hq.min().round(3),'per-ep min (first 20)',hq[:20].min(1).round(3))
# turning rate vs push magnitude by handle-angle bins, contact phase d<0.035, hinge<0.05
def rate_table(O,A):
    d = np.linalg.norm(O[...,10:13],axis=-1)
    dhq = np.diff(O[...,13],axis=1)
    dq = np.diff(O[...,jp],axis=1); err = 0.05*A[:,:-1,:7]-dq
    pushn = np.linalg.norm(err,axis=-1)
    hq=O[:,:-1,13]; dd=d[:,:-1]
    rows=[]
    for lo in [0.0,0.2,0.4,0.6,0.8,1.0,1.2]:
        m=(hq>=lo)&(hq<lo+0.2)&(dd<0.035)
        rows.append((lo, m.sum(), dhq[m].mean().round(4) if m.sum() else np.nan, pushn[m].mean().round(4) if m.sum() else np.nan, np.abs(A[:,:-1,:7][m]).sum(-1).mean().round(2) if m.sum() else np.nan))
    return rows
print('bin, n, dhq/step, |track err|, sum|a|')
for r1,r2 in zip(rate_table(O_tr,A_tr),rate_table(O_tg,A_tg)): print('tr',r1,' tg',r2)
```