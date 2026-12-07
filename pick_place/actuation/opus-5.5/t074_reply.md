HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel "keep open while moving" cue and destabilises its delayed gripper hover loop, so the first closing attempts happen above the carton and retries risk pushing it over.

The crossing metric is not calibrated. Even the original policy on the train plant gets only 38/100 "clean" crossings, yet it grasps in 93% of recorded train episodes. The policy grasps the narrower upper part of the carton, so <55 mm while passing rel z 8.5–6.5 cm and my 2.5 cm lateral threshold are not real failure conditions. I should only trust probe metrics I can check against recorded behaviour. I will compute the first-closure classification (first time the opening drops below 50 mm after being open > 70 mm, classed good/high/offset by rel z < 7.5 and lateral < 2.5 cm) directly on the recorded train and target rollouts. I will compare its rates with the probe's (train plant orig 77 good; target plant orig 3 good) and check how first-closure class relates to recorded success. If recorded rates match the probe and good first closures succeed clearly more often than high ones, first-closure "good" is the calibrated metric for ranking candidates. Otherwise I fall back to the arrival-opening numbers.

```python
def rec_first_closure(obs, ph, n):
    out = []
    for e in range(n):
        op = opening(obs[e]); relz = (obs[e, :, 51] - obs[e, :, 9]) * 100; lat = np.linalg.norm(obs[e, :, 49:51] - obs[e, :, 7:9], axis=1) * 100
        tl = np.array([tiltdeg(obs[e, t]) for t in range(500)])
        peaked = False; res_ = ('none', -1)
        for t in range(1, 500):
            if op[t] > 70: peaked = True
            if peaked and op[t] < 50 and lat[t] < 4:
                cls = 'good' if (relz[t] < 7.5 and lat[t] < 2.5) else ('high' if relz[t] >= 7.5 else 'offset')
                res_ = (cls, t); break
        out.append(res_)
    return out
fc_tr = rec_first_closure(obs_tr, ph_tr, 100); fc_tg = rec_first_closure(obs_tg, ph_tg, 20)
for nm_, fc, succ, n in [('train', fc_tr, tr['success'], 100), ('target', fc_tg, tg['success'], 20)]:
    cls_ = np.array([f[0] for f in fc])
    print('%s recorded first-closure: %s' % (nm_, {c_: int((cls_ == c_).sum()) for c_ in ['good', 'high', 'offset', 'none']}))
    for c_ in ['good', 'high', 'offset']:
        m = cls_ == c_
        if m.any(): print('    %-6s n=%2d success %.2f' % (c_, m.sum(), succ[m].mean()))
print('target per ep:', [(e, fc_tg[e][0], int(tg['success'][e])) for e in range(20)])
# probe on train plant from recorded train starts eps 0-99 (orig): already in CL? recompute class counts for reference
print('probe orig train plant:', {c_: sum(r_[0] == c_ for r_ in CL[('orig', 'train')]) for c_ in ['good', 'high', 'offset', 'none']},
      ' probe orig target plant:', {c_: sum(r_[0] == c_ for r_ in CL[('orig', 'target')]) for c_ in ['good', 'high', 'offset', 'none']})
```