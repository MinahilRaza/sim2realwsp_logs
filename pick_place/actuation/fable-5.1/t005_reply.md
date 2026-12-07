HYPOTHESIS: the target environment delays the effect of each action by a fixed ~2–3 control steps (100–150 ms action latency); the policy, trained with instantaneous response, keeps commanding motion based on stale joint states, causing overshoot and mistimed grasps/releases.

The lag-correlation of joint displacement with the action peaks at lag 0 in training (as expected for an impedance controller tracking the new target within the step) but at lag 3 in the target environment, with much higher correlation (0.88–0.91) — a clean signature of a pure delay; the gripper also shows no finger response for 6 steps after the first close command in target episode 0. I now want to pin down the delay exactly and check it is constant: for each target episode, the first step at which joint positions change (should be the same for all episodes if the delay is fixed), the per-episode best lag, and the gripper's command-to-motion lag. I also want to see how the delay breaks the task: compare the phase timeline and gripper command sequences for failed target episodes (e.g. ep 1, 2, 9) against their training counterparts.

```python
for e in range(20):
    d = np.abs(jp_tg[e,1:]-jp_tg[e,:-1]).max(1)
    first_move = np.argmax(d>1e-7)+1
    lc = lagcorr(a_tg[e:e+1], jp_tg[e:e+1])
    best = lc.mean(1).argmax()
    print(e, 'first joint move step', first_move, 'best lag', best, np.round(lc.mean(1),2))
# gripper: in target, for each episode, first close command and step where finger starts to move
for e in range(20):
    ga = tg['actions'][e,:,7]; g = tg['obs'][e,:,60]
    tc = np.argmax(ga>0.5)
    dg = np.abs(g[1:]-g[:-1])
    mv = np.where(dg[tc:]>5e-4)[0]
    print(e, 'first close cmd', tc, 'finger first moves at', (mv[0]+tc+1) if len(mv) else None, 'cmd seq', np.round(ga[tc:tc+8],1))
```