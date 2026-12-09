HYPOTHESIS: The target controller's ±0.15 per-component velocity cap (trained ±0.3) is the main difference. A slower command update (SDK every ~0.115 s) and slower arm tracking may add to it.

The observation pipeline is consistent: obs matches the npz, the logged arm_q and the previous raw action, and velocities agree at lag 0. The step time is about 0.021 s, close enough to 0.02 s. Two things need a training comparison. Commands are sent to the robot only about every 0.115 s. The arm follows its targets with a best-correlation lag of 11-17 steps, with a mean shoulder-pitch (sh1) error of 0.176 rad. I will compute the same arm-tracking lags and errors in training (arm_target_rel vs arm_q, lag-correlation, offset-free). I will also compute the velocity lag between command and measured base velocity in both environments. If the training lags and errors are similar, the arm and command timing are not new differences and the velocity cap stands as the cause. If the target lags are much larger, latency is a second cause.

```python
# training arm tracking and velocity lag
def best_lag(a,b,maxl=40):
    cs=[np.corrcoef(a[:len(a)-l], b[l:])[0,1] for l in range(maxl)]; return int(np.argmax(cs)), round(max(cs),3)
res=[]
for k in range(16):
    n=int(tr['length'][k]); at=tr['arm_target_rel'][k,:n]; q=tr['arm_q'][k,:n]
    row={'k':k}
    for j in range(5):
        row[f'lag{j}']=best_lag(at[:,j], q[:,j])[0]
    # offset between target and q for sh1: relative target vs absolute q -> compute mean(q - at)
    row['q-at mean']=np.round((q[:,:5]-at[:,:5]).mean(0),3).tolist()
    row['q-at std']=np.round((q[:,:5]-at[:,:5]).std(0),3).tolist()
    row['vlag_vy']=best_lag(tr['vel_command'][k,:n,1], tr['base_lin_vel_b'][k,:n,1])
    row['vlag_wz']=best_lag(tr['vel_command'][k,:n,2], tr['base_ang_vel_b'][k,:n,2])
    res.append(row)
print(pd.DataFrame(res).to_string())
res=[]
for k in range(16):
    p=P[k]; c=C[k]; tgt=arr(c,'arm_target_abs',6); q=arr(c,'arm_q',7); cv=arr(c,'cmd_vel',3); lv=arr(c,'lin_vel_b',3); av=arr(c,'ang_vel_b',3)
    row={'k':k}
    for j in range(5): row[f'lag{j}']=best_lag(tgt[:,j], q[:,j])[0]
    row['q-at mean']=np.round((q[:,:5]-tgt[:,:5]).mean(0),3).tolist()
    row['q-at std']=np.round((q[:,:5]-tgt[:,:5]).std(0),3).tolist()
    row['vlag_vy']=best_lag(cv[:,1], lv[:,1]); row['vlag_wz']=best_lag(cv[:,2], av[:,2])
    res.append(row)
print(pd.DataFrame(res).to_string())
```