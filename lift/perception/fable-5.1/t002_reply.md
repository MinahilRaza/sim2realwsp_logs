HYPOTHESIS: unknown

Target success is 16/20 vs 91/100 in training; failures in target episodes 0, 8, 10, 11 (returns 241, 410, 150, 150), and episode 18 succeeds with a low return (210), so something slows or disrupts the lift in the target environment. Now I will compare matched episodes directly: cube height over time, gripper-to-cube distance, reach time, grasp time, and the executed actions in training vs target for the same initial states. A systematic shift (e.g. cube lifted later, gripper closing earlier/later, arm moving slower) across all 20 episodes would reveal the environment difference; if the differences are only in failing episodes, the cause is more episode-specific.

```python
obs_tr, obs_tg = tr['obs'], tg['obs']
act_tr, act_tg = tr['actions'], tg['actions']
rew_tr, rew_tg = tr['rewards'], tg['rewards']
def first_true(mask):
    idx = np.where(mask)[0]; return idx[0] if len(idx) else -1
print("ep | lift step tr/tg | first grasp(reward>0.1 and <1) | dist@200 tr/tg | final cube z tr/tg | cube z max tr/tg")
for e in range(20):
    cz_tr, cz_tg = obs_tr[e,:,2], obs_tg[e,:,2]
    lt = first_true(tr['is_success'][e]); lg = first_true(tg['is_success'][e])
    d_tr = np.linalg.norm(obs_tr[e,:,7:10],axis=1); d_tg = np.linalg.norm(obs_tg[e,:,7:10],axis=1)
    print(e, '|', lt, lg, '|', first_true(d_tr<0.02), first_true(d_tg<0.02), '|', np.round(d_tr[200],3), np.round(d_tg[200],3), '|', np.round(cz_tr[-1],3), np.round(cz_tg[-1],3), '|', np.round(cz_tr.max(),3), np.round(cz_tg.max(),3), '| succ', int(tr['success'][e]), int(tg['success'][e]))
# initial obs comparison
print('max abs diff initial obs over 20 eps:', np.abs(obs_tr[:20,0]-obs_tg[:20,0]).max(axis=0).round(4))
```