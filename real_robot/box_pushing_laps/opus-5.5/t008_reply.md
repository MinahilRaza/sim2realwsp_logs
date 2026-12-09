HYPOTHESIS: There are two command-path differences in the target: the velocity clip at ±0.15 (half of training's 0.3) and a much longer response lag of the real walking controller (about 0.24 s vx, 0.44 s vy, 0.16 s wz vs about 0.1, 0.11, 0.06 s in training). Together they make the policy's mostly saturated base commands overshoot and oscillate, so it settles slowly and walks around the box.

The fitted tracking gain is about 1 in both environments, so the walking controller follows the command magnitude. But the best-fit lag from cmd_vel to measured velocity is 2-4 times longer on the robot: vx 12 vs 5 steps, vy about 22 vs 6, wz 8 vs 3. Next I'll split that lag across the target stages: cmd_vel → vel_smoothed (arm-control network and smoothing, which also exist in training), → sdk_sent_vel (send rate or timing), → measured velocity. I'll also check how often sdk_sent_t updates. If most of the extra lag sits after sdk_sent, it is the physical walking controller. If it sits in the send rate, it is a software timing difference. Either way it is an environment property that the weights must tolerate rather than remove.

```python
res=[]
for k,(p,c) in enumerate(zip(P,C)):
    cv=cols(c,'cmd_vel',3); vt=cols(c,'wrapper_out.vel_target',3); vs=cols(c,'wrapper_out.vel_smoothed',3); sv=cols(c,'sdk_sent_vel',3)
    lv=cols(c,'lin_vel_b',3); w=cols(c,'ang_vel_b',3); meas=np.c_[lv[:,0],lv[:,1],w[:,2]]
    st=c.sdk_sent_t.to_numpy(); upd=np.diff(st)!=0
    r=dict(k=k, send_rate=upd.mean(), send_dt=np.median(np.diff(st[1:][upd])))
    for j,nm in enumerate(['vx','vy','wz']):
        r[nm+'_cv>vt']=gain_lag(cv[:,j],vt[:,j])[0]; r[nm+'_vt>vs']=gain_lag(vt[:,j],vs[:,j])[0]
        r[nm+'_vs>sv']=gain_lag(vs[:,j],sv[:,j])[0]; L,g,rr=gain_lag(sv[:,j],meas[:,j]); r[nm+'_sv>m']=L; r[nm+'_svg']=round(g,2)
    res.append(r)
print(pd.DataFrame(res).round(3).to_string())
# training: vel_command -> walk_cmd -> measured
rt=[]
for e in range(100):
    n=int(T['length'][e]); cv=T['vel_command'][e,:n]; wc=T['walk_cmd_vel'][e,:n]
    meas=np.c_[T['base_lin_vel_b'][e,:n,0],T['base_lin_vel_b'][e,:n,1],T['base_ang_vel_b'][e,:n,2]]
    r=dict(e=e)
    for j,nm in enumerate(['vx','vy','wz']):
        r[nm+'_cv>wc']=gain_lag(cv[:,j],wc[:,j])[0]; L,g,rr=gain_lag(wc[:,j],meas[:,j]); r[nm+'_wc>m']=L; r[nm+'_g']=g
    rt.append(r)
print(pd.DataFrame(rt).median().round(2))
```