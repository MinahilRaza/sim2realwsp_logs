HYPOTHESIS: The target environment applies actions with a delay of about 3 control steps (~150 ms), so the policy's closed-loop timing breaks: the arm reacts to stale commands, overshoots and oscillates, grasps late, and often fails to grasp or lift.

The lagged correlations are very clear. In training, joint motion correlates best with the current action (lag 0). In the target, the correlation peaks at lag 3 for every joint, for example joint 0 at 0.88 versus 0.14 at lag 0. Also, a dynamics model using the lag-0 action barely explains the target data (b falls 3-10 times, and the momentum term a rises to about 0.93, as you would expect if the true driver were missing). Now I will pin down the delay exactly. I'll fit the same dynamics model to the target data with the action at each lag k = 0..5, and also at a fractional mix of two lags, to see whether the delay is a whole number of steps. I will also check the gripper: whether finger motion responds to a[7] with the same lag. If the target fit with a lag-3 action recovers training-like coefficients (a ≈ 0.83, b ≈ 0.022, R² ≈ 0.95+), that confirms a pure 3-step action delay with otherwise unchanged dynamics.

```python
def fitdyn_lag(obs, act, k, steps=slice(8,490)):
    dq = obs[:,1:,jp] - obs[:,:-1,jp]
    cmd = 0.05*np.clip(act[:,:,:7],-1,1)
    idx = np.arange(steps.start, steps.stop)
    out=[]
    for j in range(7):
        y = dq[:, idx, j].ravel()
        X = np.stack([dq[:, idx-1, j].ravel(), cmd[:, idx-k, j].ravel()],1)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X@coef
        out.append(list(coef)+[1 - r.var()/y.var()])
    return np.array(out)
for k in range(0,6):
    o = fitdyn_lag(obs_tg, act_tg, k)
    print('target lag',k,' a',o[:,0].round(3),' b',o[:,1].round(4),' R2',o[:,2].round(3))
o = fitdyn_lag(obs_tr, act_tr, 0); print('train lag 0 a',o[:,0].round(3),' b',o[:,1].round(4),' R2',o[:,2].round(3))
# gripper: finger opening change vs a[7] at lags
def gripcorr(obs, act, steps=slice(8,490)):
    g = obs[:,:,gq].sum(-1)  # total opening (approx; sign conventions)
    dg = g[:,1:]-g[:,:-1]
    idx = np.arange(steps.start, steps.stop)
    return [np.corrcoef(act[:, idx-k, 7].ravel(), dg[:, idx].ravel())[0,1] for k in range(6)]
print('gripper corr train', np.round(gripcorr(obs_tr, act_tr),3))
print('gripper corr target', np.round(gripcorr(obs_tg, act_tg),3))
print('gripper qpos sample', obs_tr[0,0,gq], obs_tr[0,100,gq])
```