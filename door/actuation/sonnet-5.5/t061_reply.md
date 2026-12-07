The time course says the handle does not stop because the policy stopped pushing; the order is the reverse.

- **Deceleration before the push fades.** In ep 2 the handle speed falls from 0.0056 to 0.002 rad/step between t = 196 and 228, while j1 is still 0.8–1.07.
- **Plateau onset.** h flattens at about t = 236–244, when j1 is still +0.6/+0.47 and then declines with the rising q1: about −10 per rad, hitting 0 at q1 ≈ 0.96.
- **Posture creep.** q1 keeps rising at 0.03–0.07 rad/s while the eef stays within a few mm of the handle, which is null-space creep.
- **Per-joint efficacy.** The fitted handle-speed efficacy per unit j1 action is 0.86× in the target (0.011 against 0.013), so j1 itself still works.

Two things interact. The needed push rises with h, and the policy's j1 push depends steeply on posture, which is shifted about 0.1–0.2 rad in q1 relative to training at the same handle angle. To see which dominates, I'll look at the successful target episodes across h bins from 0.9 to 1.5 (speed, j1 pre-clip, q1) and compare them with failures and with train. If the successes keep j1 saturated while crossing 1.1–1.4 at a similar speed, the stall comes mainly from the posture-driven fade of j1. A gain edit would then help only where j1 is unsaturated, and a persistent-push edit would be needed too.

```python
def bin_stats(obs, eps, label):
    print(f'--- {label}')
    print(' h-bin       n   speed(rad/step)  pre j1   pre j0   pre j2   pre j3   pre j5   pre j6    q1     q0')
    for lo, hi in [(0.7,0.9),(0.9,1.0),(1.0,1.1),(1.1,1.2),(1.2,1.3),(1.3,1.4),(1.4,1.5)]:
        sp, pj, q1s, q0s, n = [], [], [], [], 0
        for e in eps:
            o = obs[e]; P_ = np.asarray(policy_forward(Wc, o)[5])
            m = (o[:-1,13]>=lo)&(o[:-1,13]<hi)&(np.linalg.norm(o[:-1,10:13],axis=1)<0.05)
            if m.sum()==0: continue
            sp.append((o[1:,13]-o[:-1,13])[m]); pj.append(P_[:-1][m]); q1s.append(o[:-1,15][m]); q0s.append(o[:-1,14][m]); n += m.sum()
        if n==0: continue
        sp = np.concatenate(sp); pj = np.concatenate(pj); q1s = np.concatenate(q1s); q0s=np.concatenate(q0s)
        print(f' [{lo:.1f},{hi:.1f}) {n:5d}   {sp.mean():+.4f}        {pj[:,1].mean():+.2f}    {pj[:,0].mean():+.2f}    {pj[:,2].mean():+.2f}    {pj[:,3].mean():+.2f}    {pj[:,5].mean():+.2f}    {pj[:,6].mean():+.2f}   {q1s.mean():.2f}   {q0s.mean():.2f}')
succ_t = [e for e in range(20) if tg['success'][e]]
fail_t = [e for e in range(20) if (not tg['success'][e]) and e != 9]
low_succ = [e for e in succ_t if yaw_of(tg['obs'][e,0]) < 1.0]
bin_stats(tg['obs'], succ_t, 'TARGET successes (11 eps)')
bin_stats(tg['obs'], low_succ, 'TARGET successes with yaw<1.0 (eps %s)' % low_succ)
bin_stats(tg['obs'], fail_t, 'TARGET failures (8 eps)')
bin_stats(tr['obs'], [e for e in range(100) if tr['success'][e] and yaw_tr[e] < 0.93], 'TRAIN successes with yaw<0.93')
```