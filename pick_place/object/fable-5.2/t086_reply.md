HYPOTHESIS: The target carton is shorter (top about 5.7 cm above its origin instead of 7.5 cm), and the policy's timed, height-blind finger closing during the dive therefore meets the carton's top edge instead of its sides, so the carton is pinched, tipped or gripped too high and lost.

The model pieces fit tightly. Six of the seven joints match the remembered critically damped response (dq ≈ 0.0025·a + 0.034·qd per step), with step errors of 0.01–0.17 mrad. Forward kinematics reproduces both eef quaternions to 5e-4 and the position to 0.4 mm. The finger half-gap follows the integrated sign command with a lag of about 3.6 steps (error 0.12 mm). One practical consequence: the true arm motion is only about 16% of the commanded offset per step, so the "commanded dz" figures in my notes overstate the real descent rate by roughly a factor of six.

Next I will assemble these into a free-space closed-loop rollout with a static carton and validate it. Starting from step 20 of each recorded episode with the original weights, it should reproduce the recorded hand height and finger gap up to the recorded first touch. I also need to fix the quaternion sign conventions and check the lagged relative fields on pre-contact steps only. If the hand height at first touch is reproduced to within a few millimetres, I will trust the model's predictions for the edited weights.

```python
# ---------- sign conventions and lag checks on pre-contact data ----------
o=tg['obs'].astype(np.float64)
pre_mask=np.zeros(o.shape[:2],bool)
for e in range(o.shape[0]): pre_mask[e,2:first_move(tg,e)-1]=True
Re_=quat_to_R(o[:,:-1,52:56]); rel_pred=np.einsum('etji,etj->eti',Re_,o[:,:-1,7:10]-o[:,:-1,49:52])
print('pre-contact milk_to_eef_pos lag err max',np.abs(rel_pred-o[:,1:,0:3])[pre_mask[:,1:]].max())
qp=qmul(qinv(o[:,:-1,52:56]),o[:,:-1,10:14]); qo=o[:,1:,3:7]
for rule in ('w>=0','x>=0','none'):
    q2=qp.copy()
    if rule=='w>=0': q2=q2*np.where(q2[...,3:4]<0,-1,1)
    if rule=='x>=0': q2=q2*np.where(q2[...,0:1]<0,-1,1)
    print('  rel quat sign rule',rule,'pre-contact max err',np.abs(q2-qo)[pre_mask[:,1:]].max())
print('eef_quat x>0 always:',(tr['obs'][:,:,52]>0).all(),(tg['obs'][:,:,52]>0).all(),'| site quat w>=0 always:',(tr['obs'][:,:,59]>=0).all(),(tg['obs'][:,:,59]>=0).all())
print('milk z at step 5: target',np.round(tg['obs'][:,5,9].min(),4),np.round(tg['obs'][:,5,9].max(),4),' train',np.round(tr['obs'][:,5,9].min(),4),np.round(tr['obs'][:,5,9].max(),4))

# ---------- kinematic free-space closed-loop model ----------
CDQ=np.array([JM[j][0] for j in range(7)]); CQD=np.array([JM[j][1] for j in range(7)]); CQA=np.array([JM[j][2] for j in range(7)])
def synth_obs(q,qd,qa,f,fv,milk_p,milk_q,prev_Re,prev_pe,prev_qe):
    N=q.shape[0]; ob=np.zeros((N,64))
    Rf,pe=fk_site(q)
    qe=Rot.from_matrix(Rf@Roff_eef_quat).as_quat(); qe=qe*np.where(qe[:,0:1]<0,-1,1)
    qs=Rot.from_matrix(Rf@Roff_eef_quat_site).as_quat(); qs=qs*np.where(qs[:,3:4]<0,-1,1)
    Re=quat_to_R(qe)
    ob[:,0:3]=np.einsum('nji,nj->ni',prev_Re,milk_p-prev_pe)
    qr=qmul(qinv(prev_qe),milk_q); qr=qr*np.where(qr[:,3:4]<0,-1,1); ob[:,3:7]=qr
    ob[:,7:10]=milk_p; ob[:,10:14]=milk_q
    ob[:,14:21]=q; ob[:,21:28]=np.cos(q); ob[:,28:35]=np.sin(q); ob[:,35:42]=qd; ob[:,42:49]=qa
    ob[:,49:52]=pe; ob[:,52:56]=qe; ob[:,56:60]=qs
    ob[:,60]=f; ob[:,61]=-f; ob[:,62]=fv; ob[:,63]=-fv
    return ob,Re,pe,qe
def recon_c(actions7):
    c=np.zeros(len(actions7)+1)
    for t in range(len(actions7)): c[t+1]=np.clip(c[t]+0.2*np.sign(actions7[t]),-1,1)
    return c
def kin_rollout(W, d, eps, t0=20, T=120, milk_z=None, force_open=False):
    """free-space rollout with a static carton from the recorded state at step t0. returns dict of arrays [N,T+1,...]"""
    O0=np.stack([d['obs'][e][t0].astype(np.float64) for e in eps]); Om=np.stack([d['obs'][e][t0-1].astype(np.float64) for e in eps])
    N=len(eps); q=O0[:,14:21].copy(); qd=O0[:,35:42].copy(); qa=O0[:,42:49].copy()
    f=0.5*(O0[:,60]-O0[:,61]); fv=0.5*(O0[:,62]-O0[:,63])
    milk_p=np.stack([d['obs'][e][5,7:10].astype(np.float64) for e in eps]); milk_q=np.stack([d['obs'][e][5,10:14].astype(np.float64) for e in eps])
    if milk_z is not None: milk_p[:,2]=milk_z
    c=np.array([recon_c(d['actions'][e][:t0,7].astype(np.float64))[-1] for e in eps])
    prev_Re=quat_to_R(Om[:,52:56]); prev_pe=Om[:,49:52].copy(); prev_qe=Om[:,52:56].copy()
    out={k:[] for k in ('obs','act','c','raw7')}
    for t in range(T):
        ob,Re,pe,qe=synth_obs(q,qd,qa,f,fv,milk_p,milk_q,prev_Re,prev_pe,prev_qe)
        raw=policy_forward(W,ob)[5]; a=np.clip(raw,-1,1)
        out['obs'].append(ob); out['act'].append(a); out['c'].append(c.copy()); out['raw7'].append(raw[:,7])
        q=q+CDQ[:,0]*a[:,:7]+CDQ[:,1]*qd
        qd_new=CQD[:,0]*a[:,:7]+CQD[:,1]*qd; qa=CQA[:,0]*a[:,:7]+CQA[:,1]*qd; qd=qd_new
        s7=-1.0 if force_open else np.sign(a[:,7])
        c=np.clip(c+0.2*s7,-1,1)
        Xf_=np.stack([f,fv,c,np.ones(N)],1); f_new=np.clip(Xf_@cf_q,0.0,0.0400); fv=Xf_@cf_v; f=f_new
        prev_Re,prev_pe,prev_qe=Re,pe,qe
    return {k:np.stack(v,1) for k,v in out.items()}
Worig={n:load_original(n).astype(np.float64) for n in NAMES}
Wc3={n:np.asarray(load(n),dtype=np.float64) for n in NAMES}
# ---------- validation with the ORIGINAL weights against the recordings ----------
def validate(d,name,t0=20):
    eps=list(range(d['obs'].shape[0])); ro_=kin_rollout(Worig,d,eps,t0=t0,T=130)
    rows=[]
    for i,e in enumerate(eps):
        fm=first_move(d,e); 
        if fm-1<=t0+3 or fm-1-t0>=130: continue
        k=fm-1-t0; orec=d['obs'][e].astype(np.float64)
        ez_err=ro_['obs'][i,:k+1,51]-orec[t0:fm,51]; exy=np.linalg.norm(ro_['obs'][i,:k+1,49:51]-orec[t0:fm,49:51],axis=1)
        f_rec=0.5*(orec[t0:fm,60]-orec[t0:fm,61]); f_mod=ro_['obs'][i,:k+1,60]
        # step at which the modelled half-gap first reaches the recorded touch half-gap
        ft=f_rec[-1]; hit=np.where(ro_['obs'][i,:,60]<=ft+1e-4)[0]; kt=int(hit[0]) if len(hit) else -1
        rows.append((e,fm,k,ez_err[-1]*1000,np.abs(ez_err).max()*1000,exy[-1]*1000,(f_mod[-1]-f_rec[-1])*1000,kt-k if kt>=0 else np.nan,
                     (ro_['obs'][i,kt,51]-orec[fm-1,51])*1000 if kt>=0 else np.nan))
    df_=pd.DataFrame(rows,columns=['ep','fm','steps','ez_err_end_mm','ez_err_max_mm','exy_end_mm','f_err_end_mm','touch_step_err','touch_z_err_mm'])
    print(name,'n',len(df_)); print(df_.describe().loc[['mean','std','min','50%','max']].round(2).to_string())
    return df_,ro_
val_tg,ro_val_tg=validate(tg,'TARGET, original weights, from step 20')
val_tr,ro_val_tr=validate(tr,'TRAIN, original weights, from step 20')
```