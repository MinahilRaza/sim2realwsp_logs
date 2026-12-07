HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b = (0.015, 0.015, 0) m plus about 3 mm white noise. The policy is hurt mainly through milk_to_eef_pos, which carries R(q)^T·b. An orientation-aware first-layer correction (Fix B) removes almost all of the bias-induced action error.

"First gripper close command" is not a usable event: the policy briefly commands close at step 5–6 in most episodes. Where the close happens near the carton (seeds 8, 9, 10, 12, 15, 20, 31), the hand sits displaced by roughly +0.01 to +0.018 m in x and y relative to the matched training moment, as predicted. To measure this cleanly, I will define the approach point as the first step at which the grip site descends to within 4 cm of its height at the training grasp. I will compare the hand position relative to the true carton at that moment in target and matched training episodes. If the mechanism is right, the difference should be close to +(0.015, 0.015) in world xy. The pre-clip outputs show the gripper command is mostly saturated (median |pre-clip| 1.33), so jitter of about 0.02 should rarely flip it. Arm outputs are often unsaturated, so noise passes through but is small.

```python
rows=[]
for e in range(20):
    s=seeds[e]; p=true_pos[e]
    g=tr['phase_first_step'][s,1]
    if g<0: continue
    ztr = tr['obs'][s,g,51]
    zt_tr = tr['obs'][s,:,51]; zt_tg = tgo[e,:,51]
    t1 = np.where(zt_tr < ztr+0.04)[0][0]; 
    c2 = np.where(zt_tg < ztr+0.04)[0]
    if not len(c2): rows.append([s,tg['success'][e],t1,-1]+[np.nan]*6); continue
    t2=c2[0]
    r1 = tr['obs'][s,t1,49:51]-tr['obs'][s,0,7:9]; r2 = tgo[e,t2,49:51]-tr['obs'][s,0,7:9]
    rows.append([s,tg['success'][e],t1,t2,*r1.round(3),*r2.round(3),*(r2-r1).round(3)])
df2=pd.DataFrame(rows,columns=['seed','tg_succ','t_tr','t_tg','tr_dx','tr_dy','tg_dx','tg_dy','ddx','ddy'])
print(df2.to_string())
print('mean ddx, ddy', df2.ddx.mean().round(4), df2.ddy.mean().round(4), 'median', df2.ddx.median(), df2.ddy.median())
```