HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor), and the policy closes its gripper at a height relative to the reported carton centre learned on the 16 cm carton, so on the shorter carton it grips too near the top (pinching the tapered top, missing, or slipping).

The normalisation constants are available as obs_mean, obs_var, epsilon and clip_obs. Now I'll print the normalisation for the carton-position channels and the eef position. Then, for each episode in both environments, I'll find the first sustained close command (a[7] > 0.5 for 3 consecutive steps after step 30) and record the relative carton position in the gripper frame, the eef z, and eef z minus carton z. If the policy closes at a fixed relative offset (rz ≈ 0.05) in both environments, the grip height is set relative to the reported centre, which is too high for a shorter carton.

```python
mean = NORM['obs_mean']; var = NORM['obs_var']; sd = np.sqrt(var+NORM['epsilon'])
for k in ['milk_to_eef_pos','milk_pos','eef_pos','milk_to_eef_quat','milk_quat','gripper_qpos']:
    print(k, 'mean', np.round(mean[O[k]],4), 'sd', np.round(sd[O[k]],4))
print('clip', NORM['clip_obs'], 'eps', NORM['epsilon'])
def close_event(ac, start=30, k=3):
    c = ac[:,7]>0.5
    for t in range(start, len(c)-k):
        if c[t:t+k].all(): return t
    return -1
def close_table(ob, ac, eps_idx):
    rows=[]
    for e in eps_idx:
        t = close_event(ac[e])
        if t<0: rows.append([e,-1]+[np.nan]*5); continue
        r = ob[e,t,O['milk_to_eef_pos']]; ez=ob[e,t,O['eef_pos']][2]; mz=ob[e,t,O['milk_pos']][2]
        rows.append([e,t]+list(np.round(r,3))+[round(ez,3), round(ez-mz,3)])
    return pd.DataFrame(rows, columns=['ep','t','rx','ry','rz','ez','dz'])
ctr = close_table(otr, atr, range(100)); ctg = close_table(otg, atg, range(20))
ctr['succ']=tr['success']; ctg['succ']=tg['success']; ctg['seed']=seeds
print('TRAIN close stats (median, p10, p90):')
print(ctr[['t','rx','ry','rz','ez','dz']].describe(percentiles=[.1,.5,.9]).loc[['10%','50%','90%']].round(3))
print('TARGET:'); print(ctg.round(3).to_string(index=False))
```