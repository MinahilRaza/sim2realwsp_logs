HYPOTHESIS: The target environment delays every action by 2 control steps (about 100 ms) before it reaches the controller; the observations are not delayed. The policy's learned feedback is too aggressive for this lag, so it overshoots and oscillates near the carton, grasps late or misses, and loses grasps during lift.

The impulse-response fit shows the target response is the training response shifted about 2 steps later. In training the coefficients b0..b2 are 0.048, 0.055, 0.024; in the target b0 and b1 are about 0, and b2..b4 are 0.027, 0.034, 0.020. The reach-flag test rules out an observation delay: the reach flag computed from the true state matches the observed distances exactly at offset 0, with 100% agreement in both environments. The target's first coefficient is smaller than training's (0.027 vs 0.048), so the delay could be fractional or vary between 2 and 3 steps, or the gain could also be lower. I need to pin this down, because the size of the delay sets how strongly the fix must compensate. Next I'll fit the lag per episode (2 vs 3) and a mixed model w·cmd[t-2] + (1-w)·cmd[t-3]. I'll also measure the gripper delay directly, using the steps where a[7] flips from open to close and when the finger joints start to move. If the delay is a constant 2 steps for both arm and gripper, that confirms a pure action latency. Steps or mixtures that vary would mean the fix must hold up across a range of delays.

```python
def episode_lag(obs, act, e, steps=slice(10,490)):
    dq = obs[e,1:,jp] - obs[e,:-1,jp]
    cmd = 0.05*np.clip(act[e,:,:7],-1,1)
    idx = np.arange(steps.start, steps.stop)
    r2=[]
    for k in range(0,5):
        y = dq[idx].ravel()
        X = np.stack([dq[idx-1].ravel(), cmd[idx-k].ravel(), cmd[idx-k-1].ravel()],1)
        coef,*_ = np.linalg.lstsq(X,y,rcond=None)
        r2.append(1-(y-X@coef).var()/y.var())
    return np.array(r2)
print('per-episode R2 for lag k (AR + cmd[t-k] + cmd[t-k-1]), target:')
for e in range(20):
    print(e, episode_lag(obs_tg, act_tg, e).round(3))
print('train ep 0..4:')
for e in range(5): print(e, episode_lag(obs_tr, act_tr, e).round(3))
# gripper: close-command onsets
def grip_onsets(obs, act, E):
    res=[]
    for e in range(E):
        a7 = act[e,:,7]; g = obs[e,:,60]  # finger 1 position (opening when larger)
        on = np.where((a7[:-1] < 0) & (a7[1:] > 0))[0] + 1
        for t in on[:3]:
            if t < 5 or t > 480: continue
            dg = np.diff(g[t-2:t+8])
            res.append((e, t, np.round(dg*1000, 2)))
    return res
print('gripper finger-1 qpos change (mm/step) from step t-2 after close onset at t; train')
for r in grip_onsets(obs_tr, act_tr, 10)[:8]: print(r)
print('target')
for r in grip_onsets(obs_tg, act_tg, 10)[:8]: print(r)
```