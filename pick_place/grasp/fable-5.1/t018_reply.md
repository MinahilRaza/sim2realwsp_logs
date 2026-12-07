HYPOTHESIS: the target gripper's position target ramps ~3x more slowly, delaying finger closure and, via wind-up of the ramped target while the fingers are blocked by the carton, delaying release ~3x (≈20+ steps instead of ~7-9), while the policy's arm timing is configuration-driven, so grasps are missed/toppled and releases drift past the compartment.

Training landing spots have only 3.6–5 cm margin to the compartment bounds and the hand drifts a median 9.3 cm during the ~9-step release, so with a 3x longer release the drift must be cut by ~3x to land in the same spot — a uniform arm time dilation does exactly this for both the closing and the release. Before building it, I verify the wind-up/release claim on the target successes (steps from the open command to placing, and when the fingers actually start to move) against matched training episodes, and check the max training place time for the 500-step budget.

```python
def release_stats(O, A, pfs, label):
    res=[]
    for e in range(O.shape[0]):
        pl = pfs[e,4]
        if pl<0: continue
        cmd = A[e,:,7]; op=None
        for t in range(pl, 0, -1):
            if cmd[t] > 0.5: op=t+1; break
        if op is None: continue
        gq = O[e,:,60]
        mv = np.where(gq[op:pl+1] > gq[op]+0.001)[0]
        t_move = mv[0] if len(mv) else -1
        drift = np.linalg.norm(O[e,pl,49:51]-O[e,op,49:51])
        res.append((e, op, pl-op, t_move, gq[op], drift))
    res=np.array(res)
    print(label, 'n', len(res))
    print('   open->place steps: median %.1f  range %s' % (np.median(res[:,2]), np.percentile(res[:,2],[10,90])))
    print('   open->fingers start opening: median %.1f range %s' % (np.median(res[:,3]), np.percentile(res[:,3],[10,90])))
    print('   gq at open: median %.4f ; drift median %.3f, 90pct %.3f' % (np.median(res[:,4]), np.median(res[:,5]), np.percentile(res[:,5],90)))
    return res
r_tr = release_stats(tr['obs'], tr['actions'], tr['phase_first_step'], 'TRAIN')
r_tg = release_stats(tg['obs'], tg['actions'], tg['phase_first_step'], 'TARGET (successes)')
print(r_tg.round(3))
pt = tr['phase_first_step'][:,4]; print('training place times: max', pt.max(), ' pct 95/99', np.percentile(pt[pt>=0],[95,99]))
```