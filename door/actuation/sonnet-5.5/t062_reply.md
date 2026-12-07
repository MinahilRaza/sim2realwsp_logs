HYPOTHESIS: The target arm delivers only about 0.56× of the training push torque (kp ≈ 0.56× with a 2-step delay). On low-yaw doors the handle then needs more force than the arm gives once h passes about 1.0, and the arm's redundant-joint creep shifts posture, which fades the policy's j1 push, so h plateaus near 1.1 rad.

The time course showed the handle decelerating while j1 is still near 0.8–1.0, and j1 fading only afterwards as q1 creeps up. I'm resending the h-bin comparison across successes, failures and training low-yaw doors, with speed, pre-clip j0–j6, q1 and q0 per bin. If successful target episodes keep j1 saturated and sustain speed through 1.1–1.4, the posture-driven fade of j1 is the key. If they also slow near 1.1 even at a saturated j1, the force limit is. That decides whether the edit must raise force (gain), make the push persist, or both.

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