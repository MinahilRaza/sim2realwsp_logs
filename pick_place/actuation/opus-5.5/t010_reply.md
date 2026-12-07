HYPOTHESIS: A constant 2-step action delay in the target environment makes the policy's high-gain reaching and gripper loops overshoot near the carton. The hand bumps and topples the upright carton (or closes the gripper at the wrong moment), so grasps are missed, made on a toppled carton, or lost during carry.

The episode summaries show the failure mechanism directly. In target episodes 2, 9, 10 and 16, the carton centre falls about 5 cm before any grasp (at steps ~70, ~240, ~120 and ~100), meaning the carton was knocked over. The policy then fumbles: the gripper opens and closes repeatedly and grasp is never achieved, or comes only late. In episodes 13 and 18 the carton is lifted (by 16 and 9 cm) but dropped before reaching the compartment. In episode 1 the grasp only comes at step 250. In training the matched episodes approach smoothly, close once and lift. The high-frequency wobble measure did not discriminate much, so the harm is in the low-frequency overshoot and gripper timing, not in fast jitter. Now I'll quantify toppling: the carton tilt from milk_quat (the z-axis world component 1-2(x²+y²)) for all 100 training and 20 target episodes. I'll record whether and when it tips, and whether that happens before the first grasp. If toppling is common in the target and rare in training, and explains most failures, then the fix must chiefly make the approach and grasp precise under delay.

```python
def tilt(obs):
    q = obs[:,:,10:14]
    return 1 - 2*(q[...,0]**2 + q[...,1]**2)   # cos(tilt angle)
def topple_stats(obs, pf, succ):
    c = tilt(obs); res=[]
    for e in range(obs.shape[0]):
        tipped = np.where(c[e] < 0.7)[0]
        t_tip = tipped[0] if len(tipped) else -1
        res.append((e, t_tip, pf[e,1], succ[e]))
    return res
rt = topple_stats(obs_tr, tr['phase_first_step'], tr['success'])
rg = topple_stats(obs_tg, tg['phase_first_step'], tg['success'])
tip_tr = np.array([r[1]>=0 for r in rt]); tipbefore_tr = np.array([(r[1]>=0) and (r[2]<0 or r[1]<r[2]) for r in rt])
tip_tg = np.array([r[1]>=0 for r in rg]); tipbefore_tg = np.array([(r[1]>=0) and (r[2]<0 or r[1]<r[2]) for r in rg])
print('train: tipped at any time %.2f, tipped before first grasp %.2f' % (tip_tr.mean(), tipbefore_tr.mean()))
print('train success | tipped-before-grasp:', tr['success'][tipbefore_tr].mean() if tipbefore_tr.any() else None, ' | not:', tr['success'][~tipbefore_tr].mean())
print('target: tipped any %.2f, before grasp %.2f' % (tip_tg.mean(), tipbefore_tg.mean()))
for r in rg: print('TG ep %d tip_step %d grasp_first %d success %s' % r)
print('train first20 tip steps', [r[1] for r in rt[:20]])
```