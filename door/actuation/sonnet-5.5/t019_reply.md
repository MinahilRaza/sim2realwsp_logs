HYPOTHESIS: the target environment adds a 2-step action delay and roughly halves the arm stiffness; this slows and weakens the sweep, so the arm often reaches a posture (q2 sagging toward -0.75 and above, q1 near 0.9-1.1) where the policy's output has a fixed point that does not turn the handle further, a basin that exists in training too (episode 11) but is rare there.

Training episode 11 ends in exactly the same stall action [0.37, -0.33, 1, 1, -0.5, 0.67, -0.19] with q ≈ [0.5, 0.83, -0.75, ...], so the stall is a fixed point of the policy itself, not something new in the target; the target just enters it much more often. Training failures 9, 34, 49, 56 and 78 are a different failure (never reaching the handle), which also exists in the target (episode 9). To see how the target episodes enter the basin, I'll compare, at fixed handle angles during the sweep, the joint configuration and the end-effector-to-handle geometry of target successes, target stalls and training successes, to find which variable separates them early.

```python
def state_at_handle(O, eps, hv, key):
    out=[]
    for e in eps:
        h=O[e,:,13]
        idx=np.where(h>hv)[0]
        if len(idx)==0: continue
        t=idx[0]
        out.append(np.concatenate([[t],O[e,t,14:21],O[e,t,10:13],O[e,t,60:62],O[e,t,35:42]]))
    return np.array(out)
tr_ok=[e for e in range(20) if tr['success'][e]]
tg_ok=[e for e in range(20) if tg['success'][e]]
tg_st=[e for e in fail_tg if e!=9]
for hv in [0.3,0.7,1.0]:
    print(f'--- first time handle>{hv}:  [t | q0..q6 | h2e xyz | grip2 | vel0..6]')
    for nm,eps,O in [('train ok',tr_ok,O_tr),('tgt ok',tg_ok,O_tg),('tgt stall',tg_st,O_tg)]:
        s=state_at_handle(O,eps,hv,nm); print(f'{nm:10s} n={len(s)}', s.mean(0)[:14].round(3), 'vel',s.mean(0)[14:].round(2))
# per-episode: q2 and q1 at handle>0.7 for stall vs ok in target
print('per-ep t, q1,q2 at handle>0.7 (target):')
for e in range(20):
    s=state_at_handle(O_tg,[e],0.7,'')
    if len(s): print(e, 'succ' if tg['success'][e] else 'FAIL', s[0][[0,2,3]].round(2), 'h2e',s[0][8:11].round(3))
```