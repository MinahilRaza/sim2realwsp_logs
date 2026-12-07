HYPOTHESIS: The target carton is shorter (top about 5.7 cm above its origin instead of 7.5 cm), and the policy's timed, height-blind finger closing during the dive therefore meets the carton's top edge instead of its sides, so the carton is pinched, tipped or gripped too high and lost.

Over the long horizon from step 20 to first touch (50–100 steps) the rollout model drifts too much to be useful: hand height at touch is off by 8 mm standard deviation and the touch step by 11 steps. That is expected, because the gripper sign dithering makes the closed loop sensitive to small errors. The relevant horizon is much shorter, since the edit only changes behaviour from the moment the original first wants to close in the final approach, 10–20 steps before touch.

So I will re-validate with a per-episode start a fixed number of steps before the recorded first touch (8, 12, 16 and 20). I will also check how often my relative-quaternion sign rule matches the recording pre-contact, because that reading sits near a sign ambiguity. Finally I will print the recorded finger half-gap at first touch and during the stable grasp in the target episodes, to define when the fingers reach the carton's sides. If the short-horizon error in hand height is about 3 mm or less, the model is good enough to compare predicted touch depths between the original and edited weights.

```python
def kin_rollout2(W, d, eps, t0s, T=60, milk_z=None, hold_open=False):
    eps=list(eps); t0s=np.asarray(t0s)
    O0=np.stack([d['obs'][e][t].astype(np.float64) for e,t in zip(eps,t0s)]); Om=np.stack([d['obs'][e][t-1].astype(np.float64) for e,t in zip(eps,t0s)])
    N=len(eps); q=O0[:,14:21].copy(); qd=O0[:,35:42].copy(); qa=O0[:,42:49].copy()
    f=0.5*(O0[:,60]-O0[:,61]); fv=0.5*(O0[:,62]-O0[:,63])
    milk_p=np.stack([d['obs'][e][5,7:10].astype(np.float64) for e in eps]); milk_q=np.stack([d['obs'][e][5,10:14].astype(np.float64) for e in eps])
    if milk_z is not None: milk_p[:,2]=milk_z
    c=np.array([recon_c(d['actions'][e][:t,7].astype(np.float64))[-1] for e,t in zip(eps,t0s)])
    prev_Re=quat_to_R(Om[:,52:56]); prev_pe=Om[:,49:52].copy(); prev_qe=Om[:,52:56].copy()
    out={k:[] for k in ('obs','act','c','raw7')}
    for t in range(T):
        ob,Re,pe,qe=synth_obs(q,qd,qa,f,fv,milk_p,milk_q,prev_Re,prev_pe,prev_qe)
        raw=policy_forward(W,ob)[5]; a=np.clip(raw,-1,1)
        out['obs'].append(ob); out['act'].append(a); out['c'].append(c.copy()); out['raw7'].append(raw[:,7])
        q=q+CDQ[:,0]*a[:,:7]+CDQ[:,1]*qd
        qd_new=CQD[:,0]*a[:,:7]+CQD[:,1]*qd; qa=CQA[:,0]*a[:,:7]+CQA[:,1]*qd; qd=qd_new
        s7=-np.ones(N) if hold_open else np.sign(a[:,7])
        c=np.clip(c+0.2*s7,-1,1)
        Xf_=np.stack([f,fv,c,np.ones(N)],1); f_new=np.clip(Xf_@cf_q,0.0,0.0400); fv=Xf_@cf_v; f=f_new
        prev_Re,prev_pe,prev_qe=Re,pe,qe
    return {k:np.stack(v,1) for k,v in out.items()}
# relative quaternion sign rule agreement pre-contact
for d,nm_d in ((tg,'target'),(tr,'train')):
    o=d['obs'].astype(np.float64); pm=np.zeros(o.shape[:2],bool)
    for e in range(o.shape[0]): pm[e,2:first_move(d,e)-1]=True
    qp=qmul(qinv(o[:,:-1,52:56]),o[:,:-1,10:14]); qp=qp*np.where(qp[...,3:4]<0,-1,1); qo=o[:,1:,3:7]
    er_=np.abs(qp-qo).max(-1)[pm[:,1:]]
    print(nm_d,'rel-quat sign rule w>=0: frac of pre-contact steps matching (err<0.02):',(er_<0.02).mean(),'| |w| recorded: median %.4f, p5 %.5f'%(np.median(np.abs(qo[...,3][pm[:,1:]])),np.percentile(np.abs(qo[...,3][pm[:,1:]]),5)))
def validate2(d,name,K):
    eps=[e for e in range(d['obs'].shape[0]) if first_move(d,e)-K>22]
    fms=np.array([first_move(d,e) for e in eps]); t0s=fms-1-K
    ro_=kin_rollout2(Worig,d,eps,t0s,T=K+25)
    rows=[]
    for i,e in enumerate(eps):
        fm=fms[i]; orec=d['obs'][e].astype(np.float64)
        ez_err=ro_['obs'][i,:K+1,51]-orec[t0s[i]:fm,51]; exy=np.linalg.norm(ro_['obs'][i,:K+1,49:51]-orec[t0s[i]:fm,49:51],axis=1)
        f_rec=0.5*(orec[t0s[i]:fm,60]-orec[t0s[i]:fm,61]); f_mod=ro_['obs'][i,:K+1,60]
        ft=f_rec[-1]; hit=np.where(ro_['obs'][i,:,60]<=ft+1e-4)[0]; kt=int(hit[0]) if len(hit) else -1
        rows.append((e,fm,ez_err[-1]*1000,np.abs(ez_err).max()*1000,exy[-1]*1000,(f_mod[-1]-f_rec[-1])*1000,kt-K if kt>=0 else np.nan,
                     (ro_['obs'][i,kt,51]-orec[fm-1,51])*1000 if kt>=0 else np.nan))
    df_=pd.DataFrame(rows,columns=['ep','fm','ez_err_end_mm','ez_err_max_mm','exy_end_mm','f_err_end_mm','touch_step_err','touch_z_err_mm'])
    s_=df_.describe().loc[['mean','std','min','50%','max']].round(2)
    print('%s K=%d n=%d | ez_err_end mm mean %.2f sd %.2f [%.1f,%.1f] | exy_end mm med %.2f max %.1f | f_err_end mm mean %.2f sd %.2f [%.1f,%.1f] | touch step err mean %.2f sd %.2f [%g,%g] | touch z err mm mean %.2f sd %.2f [%.1f,%.1f] | no-touch %d'%(
        name,K,len(df_),s_.loc['mean','ez_err_end_mm'],s_.loc['std','ez_err_end_mm'],s_.loc['min','ez_err_end_mm'],s_.loc['max','ez_err_end_mm'],
        s_.loc['50%','exy_end_mm'],s_.loc['max','exy_end_mm'],s_.loc['mean','f_err_end_mm'],s_.loc['std','f_err_end_mm'],s_.loc['min','f_err_end_mm'],s_.loc['max','f_err_end_mm'],
        s_.loc['mean','touch_step_err'],s_.loc['std','touch_step_err'],s_.loc['min','touch_step_err'],s_.loc['max','touch_step_err'],
        s_.loc['mean','touch_z_err_mm'],s_.loc['std','touch_z_err_mm'],s_.loc['min','touch_z_err_mm'],s_.loc['max','touch_z_err_mm'],df_['touch_step_err'].isna().sum()))
    return df_
for K in (8,12,16,20):
    v1=validate2(tg,'TARGET',K); v2=validate2(tr,'TRAIN ',K)
# finger half-gap at first touch and during stable grasp, target
rows=[]
for e in range(20):
    o=tg['obs'][e].astype(np.float64); fm=first_move(tg,e); f=0.5*(o[:,60]-o[:,61])
    g=tg['phases'][e][:,1]; lifted=tg['phases'][e][:,2]
    cc=recon_c(tg['actions'][e][:,7].astype(np.float64))
    # first step of the final run of close commands before fm
    a7=tg['actions'][e][:fm,7]; t=fm-1
    while t>0 and a7[t-1]>0: t-=1
    first_pos=np.where(cc[:fm]>-0.99)[0]
    rows.append((int(tg['seed'][e]),bool(tg['success'][e]),fm,f[fm-1]*1000,f[np.roll(g,1)&np.roll(lifted,1)].mean()*1000 if lifted.any() else np.nan,cc[fm-1],t,fm-t,int((a7[max(fm-40,0):]>0).sum()),
                 (o[fm-1,51]-o[5,9])*100,(0.8+TOP_RATIO*(o[5,9]-0.8)-o[fm-1,51])*100))
ft_tab=pd.DataFrame(rows,columns=['seed','succ','fm','f_touch_mm','f_lifted_mm','c_at_touch','final_close_start','final_close_len','close_steps_last40','site_above_origin_cm','depth_below_top_cm'])
print(ft_tab.sort_values('succ').round(2).to_string())
```