HYPOTHESIS: the target environment adds a latency of about 2 control steps (100 ms) between the policy's action and its effect (or equivalently delayed observations), so the policy — trained on an immediate response — acts on stale state information and overshoots/mis-times its reach, grasp and release.

In the matched episode the target joints do not move at all during steps 1 and 2 and start moving at step 3, whereas in training they move immediately; this is the signature of a pure delay rather than a gain change. I will now confirm it over whole episodes: cross-correlate per-step joint displacement (and velocity) with the action at lags 0..5 in both environments to find the lag at which the response is best explained; in training the best lag should be 0–1, in the target it should be shifted by 2. I will also check the gripper command-to-finger-motion lag, and check whether the recorded phases/rewards (computed from true state) align with obs[t+1] or with a shifted obs, to tell action delay from observation delay.

```python
def lagcorr(a, jp, lags=range(0,7)):
    out=[]
    for k in lags:
        # delta jp at step t -> t+1 vs action at t-k
        x = 0.05*a[:, :500-1-k].reshape(-1,7)
        y = (jp[:, 1+k:]-jp[:, k:-1]).reshape(-1,7)
        out.append([np.corrcoef(x[:,j],y[:,j])[0,1] for j in range(7)])
    return np.array(out)
print('train lag corr (rows lag 0..6, cols joints)'); print(np.round(lagcorr(a_tr, jp_tr),3))
print('target lag corr'); print(np.round(lagcorr(a_tg, jp_tg),3))
# gripper: action a[7] vs gripper_qpos change
def glag(a, obs, lags=range(0,7)):
    g = obs[:, :, 60]  # finger joint
    out=[]
    for k in lags:
        x = a[:, :500-1-k, 7].ravel(); y = (g[:, 1+k:]-g[:, k:-1]).ravel()
        out.append(np.corrcoef(x,y)[0,1])
    return np.round(out,3)
print('gripper lag corr train', glag(tr['actions'], tr['obs']))
print('gripper lag corr target', glag(tg['actions'], tg['obs']))
# first gripper close command and finger response in ep0
g_tr = tr['obs'][0,:,60]; g_tg = tg['obs'][0,:,60]
ga_tr = tr['actions'][0,:,7]; ga_tg = tg['actions'][0,:,7]
tc = np.argmax(ga_tr>0.5); print('train first close cmd', tc, 'finger', np.round(g_tr[tc-1:tc+6],4))
tc2 = np.argmax(ga_tg>0.5); print('target first close cmd', tc2, 'finger', np.round(g_tg[tc2-1:tc2+6],4))
```