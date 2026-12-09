HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

The surrogate is not trustworthy yet. The training loop matches late distances on the four goals but succeeds only 65 times against 94 recorded, and the target loop oscillates far harder than the robot did (joint speed spread about 1.3 rad/s against 0.1-1). That points to a mistake in my reconstruction rather than a finding. I will check it piece by piece: first-step observation and action against the record, then open-loop replay of the recorded actions through each command path.

```python
# 1) first-step observation / action
for name,env,D,init in (('tr','tr',tr,init_tr),('tg','tg',tg,init_tg)):
    o = simulate(W0orig, env, init, T=3, noise=0.0, collect=True)
    rec = D['obs'][:,0].astype(float)
    diff = np.abs(o['O'][0]-rec)
    print(name, 'obs0 max diff by field', {f: round(float(diff[:,OBS_FIELDS[f]].max()),3) for f in ['hist5_arm_q_rel','hist5_arm_qd','hist5_target_b','hist5_err5','hist5_tip_vel','hist0_arm_q_rel','act_hist9','base_lin_vel','body_pose']})
    print('   action0 diff', np.round(np.abs(o['A'][0]-D['actions'][:,0]).mean(0),3))
# 2) open loop replay of recorded actions through target command path
def openloop_tg(i, n=250):
    x=tlogs[i]; A=tg['actions'][i]; des=x['filt'][0].copy(); rq=x['ref'][0].copy(); rv=x['refv'][0].copy()
    out_ref=[rq.copy()]; preds=[]
    for k in range(1,n):
        raw = CENTER + np.clip(A[k,:6],-1,1)*HALF
        des = 0.5*des+0.5*raw
        rq,rv = ref_advance(rq,rv,np.clip(des,LOW,UP),0.02)
        out_ref.append(rq.copy())
        p,_ = ref_advance(rq,rv,np.clip(des,LOW,UP),0.2); preds.append(p)
    return np.array(out_ref), np.array(preds)
r,p = openloop_tg(1)
print('ref replay err', np.abs(r - tlogs[1]['ref'][:250]).max(0))
x=tlogs[1]; new = np.r_[False, np.diff(x['sent_t'])!=0]
ks = np.where(new[:250])[0]
print('sent replay err (pred at send step)', np.abs(p[ks-1]-x['sent'][ks]).mean(0), 'offset check', np.abs(p[ks-2]-x['sent'][ks]).mean(0))
# 3) training open loop: recorded actions -> filtered goal -> delayed reference -> joints
def openloop_tr(i,n=300):
    des=tr['filtered_goal'][i,0].astype(float); rq=tr['reference_q'][i,0].astype(float); rv=tr['reference_qd'][i,0].astype(float)
    q=tr['arm_q'][i,0].astype(float); v=tr['arm_qd'][i,0].astype(float)
    wn=np.array([p[0] for p in pdfit]); z=np.array([p[1] for p in pdfit])
    refs=[rq.copy()]; qs=[q.copy()]; dl=[des.copy(),des.copy(),des.copy()]; filt=[des.copy()]
    for k in range(1,n):
        raw = CENTER + np.clip(tr['actions'][i,k,:6],-1,1)*HALF
        des=0.5*des+0.5*raw; dl=[des.copy()]+dl[:-1]; goal=np.clip(dl[2],LOW,UP); filt.append(des.copy())
        for s in range(10):
            v=v+0.002*(wn**2*(rq-q)-2*z*wn*v); q=q+0.002*v
            cap=np.minimum(1.2,np.abs(goal-rq)/0.10); rq,rv=adv_ref(rq,rv,goal,cap,1.2,8.0,0.002)
        refs.append(rq.copy()); qs.append(q.copy())
    return np.array(refs), np.array(qs), np.array(filt)
refs,qs,filt = openloop_tr(1)
print('train filt err', np.nanmax(np.abs(filt-tr['filtered_goal'][1,:300]),0))
print('train ref err', np.abs(refs[5:]-tr['reference_q'][1,5:300]).max(0), 'mean', np.abs(refs[5:]-tr['reference_q'][1,5:300]).mean(0))
print('train q err', np.abs(qs[5:]-tr['arm_q'][1,5:300]).max(0), 'mean', np.abs(qs[5:]-tr['arm_q'][1,5:300]).mean(0))
print('rows recorded vs ref goal', np.abs(tr['reference_goal'][1,5:50]-tr['filtered_goal'][1,3:48]).max(), np.abs(tr['reference_goal'][1,5:50]-tr['filtered_goal'][1,4:49]).max(), np.abs(tr['reference_goal'][1,5:50]-tr['filtered_goal'][1,2:47]).max())
```