HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz.

Removing body motion and gripper motion from the recorded observations barely changes the actions (0.01-0.03 rms), so the over-ringing does not come from those simplifications. The next check is semi-open-loop: drive the surrogate arm with the recorded commands, compute the policy's actions from the surrogate's joint states, and compare them with the recorded actions at late times. If surrogate states alone already inflate the action ripple, the arm model's small errors are being amplified by the policy; if not, the difference lies in how the loop is closed in time.

```python
def semi_open(i, model='indep'):
    x=tlogs[i]; n=len(x['q'])
    params_idx_local=list(range(6))
    global params_idx
    params_idx=params_idx_local
    pos,vel=arm_open(x,(PJ[:,0],PJ[:,1],PJ[:,2],PJ[:,3]))
    if model=='arx':
        tg_,r,q=grids[i]
        qs=free_r(RARX,i,6,6); tm=x['loop_t']-x['loop_t'][0]
        pos=np.stack([np.interp(tm,tg_,qs[:,j]) for j in range(6)],1)
        vv=np.vstack([np.zeros(6),np.diff(qs,axis=0)/DT])
        vel=np.stack([np.interp(tm,tg_,vv[:,j]) for j in range(6)],1)
    O=tg['obs'][i,:n].astype(np.float64).copy()
    # replace joint states in all history frames
    for h_ in range(6):
        o=12+23*h_
        idx=np.maximum(np.arange(n)-(5-h_),0)
        q7=O[:,o:o+7]+DEF7; qd7=O[:,o+7:o+14].copy()
        q7[:,:6]=pos[idx]; qd7[:,:6]=vel[idx]
        tip,tv=fk_batch(q7,qd7)
        O[:,o:o+7]=q7-DEF7; O[:,o+7:o+14]=qd7; O[:,o+17:o+20]=5*(O[:,o+14:o+17]-tip); O[:,o+20:o+23]=tv
    return np.clip(fwd(W32(W0orig),O.astype(np.float32)),-3,3), pos, vel
for model in ['indep','arx']:
    rms=[];rms_r=[];dif=[]
    for i in range(20):
        n=tg['length'][i]
        a,pos,vel=semi_open(i,model)
        n=min(n,len(a))
        ar=tg['actions'][i,:n]
        rms.append(((a-smooth(a))[100:-8]**2).mean(0)); rms_r.append(((ar-smooth(ar))[100:-8]**2).mean(0)); dif.append(((a[:n]-ar)[100:]**2).mean(0))
        if i in (0,1): print(model,'rollout',i,'ripple sim-states', np.round(np.sqrt(rms[-1])[:6],3), 'recorded', np.round(np.sqrt(rms_r[-1])[:6],3), 'diff', np.round(np.sqrt(dif[-1])[:6],3))
    print(model, 'ALL ripple', np.round(np.sqrt(np.mean(rms,0))[:6],3), 'rec', np.round(np.sqrt(np.mean(rms_r,0))[:6],3), 'diff', np.round(np.sqrt(np.mean(dif,0))[:6],3))
```