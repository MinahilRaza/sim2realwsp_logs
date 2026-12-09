HYPOTHESIS: The target controller clips the base velocity command to ±0.15 per axis, half the training range of 0.3. The policy uses more than 0.15 most of the time (vy and wz in about 88% of training steps), so its base motion is cut and distorted in the target; the walking response itself may also differ.

The logs confirm that target cmd_vel equals clip(act_vel, ±0.15) at every step. The policy's commands exceed 0.15 in 27-97% of target steps per axis, and in 47-89% of training steps where the training stage passes them through unchanged (walk_cmd_vel tracks up to about 0.33). Before deciding how to fix it, I need to know whether the clip is the only difference, or whether the real walking controller also tracks the sent command differently. Next I'll compare the stages below the clip in both environments: the arm-control output vel_target/vel_smoothed → sent command → measured body velocity. I'll fit a gain and lag of the measured velocity against the sent command for each environment. If gain and lag match between environments, the clip alone explains the base-motion change. A different gain, lag or deadband would be a second cause.

```python
def gain_lag(cmd, meas, maxlag=40):
    best=None
    for L in range(0,maxlag):
        c = cmd[:len(cmd)-L] if L>0 else cmd; mm = meas[L:]
        ok = ~np.isnan(c)&~np.isnan(mm)
        if ok.sum()<100: continue
        g = np.dot(c[ok],mm[ok])/np.dot(c[ok],c[ok]); r = np.corrcoef(c[ok],mm[ok])[0,1]
        if best is None or r>best[2]: best=(L,g,r)
    return best
res=[]
for k,(p,c) in enumerate(zip(P,C)):
    sv = cols(c,'sdk_sent_vel',3); lv = cols(c,'lin_vel_b',3); w = cols(c,'ang_vel_b',3); cv=cols(c,'cmd_vel',3)
    vs = cols(c,'wrapper_out.vel_smoothed',3)
    meas = np.c_[lv[:,0],lv[:,1],w[:,2]]
    r = dict(k=k)
    for j,nm in enumerate(['vx','vy','wz']):
        L,g,rr = gain_lag(cv[:,j], meas[:,j]); r[nm+'_lag']=L; r[nm+'_g']=g; r[nm+'_r']=rr
        r[nm+'_maxsent']=np.nanmax(np.abs(sv[:,j]))
    res.append(r)
print(pd.DataFrame(res).round(2).to_string())
rt=[]
for e in range(100):
    n=int(T['length'][e]); cv=T['vel_command'][e,:n]; wc=T['walk_cmd_vel'][e,:n]
    meas=np.c_[T['base_lin_vel_b'][e,:n,0],T['base_lin_vel_b'][e,:n,1],T['base_ang_vel_b'][e,:n,2]]
    r=dict(e=e)
    for j,nm in enumerate(['vx','vy','wz']):
        L,g,rr=gain_lag(cv[:,j],meas[:,j]); r[nm+'_lag']=L; r[nm+'_g']=g; r[nm+'_r']=rr
    rt.append(r)
rt=pd.DataFrame(rt); print(rt.describe().round(2).to_string())
```