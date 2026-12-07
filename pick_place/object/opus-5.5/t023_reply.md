HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's dip-and-close grasp depth is set by absolute arm height, so its first closure lands on or above the short carton's top, and recovery through slow retries often fails.

While the carton is static, milk_to_eef_pos equals R_tᵀ(milk − eef_t) with no lag (0.01 mm rms), so the stated one-step lag can only show up through carton motion, which doesn't matter before contact. I now have every piece for a kinematic model of the approach fitted from data. It covers joint AR response, joint_vel/acc formulas, FK for eef_pos and both quaternions, a static carton, the gripper sign integrator and finger lag. I'll fit the per-joint coefficients on pre-contact windows of many training episodes. Then I'll validate by starting from recorded states 25 steps before the first closure and rolling out with the original policy. The model is useful if it reproduces the recorded closure step (within about ±3) and closure height (within about ±5 mm) for training and target episodes alike.

```python
# fit joint and velocity models on pre-contact windows
rows_q=[[] for _ in range(7)]; rows_v=[[] for _ in range(7)]; rows_a=[[] for _ in range(7)]
grip_rows=[]
for e in range(0,100,3):
    o=tr['obs'][e]; a=tr['actions'][e]; g=o[:,60]-o[:,61]
    tc=np.argmax((g<0.06)&(np.arange(500)>30))
    if tc<40: continue
    ts=np.arange(5,tc)
    for j in range(7):
        rows_q[j].append(np.c_[0.05*np.clip(a[ts,j],-1,1), o[ts,14+j]-o[ts-1,14+j], o[ts+1,14+j]-o[ts,14+j]])
        rows_v[j].append(np.c_[(o[ts+1,14+j]-o[ts,14+j])/0.05,(o[ts,14+j]-o[ts-1,14+j])/0.05, o[ts+1,35+j]])
        rows_a[j].append(np.c_[(o[ts+1,35+j]-o[ts,35+j])/0.05, o[ts+1,42+j]])
    c=grip_integrator(a[:,7],0.0)
    grip_rows.append(np.c_[0.04*(1-c[ts])-g[ts], g[ts+1]-g[ts], o[ts+1,62]-o[ts+1,63], (g[ts+1]-g[ts])/0.05])
CQ=[];CV=[];CA=[]
for j in range(7):
    M=np.vstack(rows_q[j]); cq=np.linalg.lstsq(M[:,:2],M[:,2],rcond=None)[0]; CQ.append(cq)
    M=np.vstack(rows_v[j]); cv=np.linalg.lstsq(M[:,:2],M[:,2],rcond=None)[0]; CV.append(cv)
    M=np.vstack(rows_a[j]); ca=np.linalg.lstsq(M[:,:1],M[:,1],rcond=None)[0]; CA.append(ca)
CQ=np.array(CQ);CV=np.array(CV);CA=np.array(CA)[:,0]
G=np.vstack(grip_rows); kg=np.dot(G[:,0],G[:,1])/np.dot(G[:,0],G[:,0])
kv=np.dot(G[:,3],G[:,2])/np.dot(G[:,3],G[:,3])
print('CQ',CQ.round(3)); print('CV',CV.round(3)); print('CA',CA.round(3)); print('kg %.3f kv %.3f'%(kg,kv))
Rsite=Rot.from_euler('z',-90,degrees=True)
Rfl2eef=Rot.from_euler('z',-45,degrees=True)
def synth_obs(prev, q, qprev, qpp, jv_prev, gopen, gopen_prev, milk_pos, milk_quat):
    o=prev.copy()
    o[14:21]=q; o[21:28]=np.cos(q); o[28:35]=np.sin(q)
    jv=(CV[:,0]*(q-qprev)+CV[:,1]*(qprev-qpp))/0.05; o[35:42]=jv
    o[42:49]=CA*(jv-jv_prev)/0.05
    T=fk_flange(q); p=T[:3,3]+sol[:3]+T[:3,2]*sol[3]
    Re=Rot.from_matrix(T[:3,:3])*Rfl2eef; qe=Re.as_quat()
    if np.dot(qe,prev[52:56])<0: qe=-qe
    o[49:52]=p; o[52:56]=qe
    qs=(Re*Rsite).as_quat(); 
    if np.dot(qs,prev[56:60])<0: qs=-qs
    o[56:60]=qs
    o[7:10]=milk_pos; o[10:14]=milk_quat
    o[0:3]=Re.inv().apply(milk_pos-p); rq=(Re.inv()*Rot.from_quat(milk_quat)).as_quat()
    if np.dot(rq,prev[3:7])<0: rq=-rq
    o[3:7]=rq
    o[60]=gopen/2; o[61]=-gopen/2; v=kv*(gopen-gopen_prev)/0.05; o[62]=v/2; o[63]=-v/2
    return o
# check synth reproduces recorded obs from recorded states (one-step consistency)
o=tr['obs'][3]; t=60
s_=synth_obs(o[t-1], o[t,14:21], o[t-1,14:21], o[t-2,14:21], o[t-1,35:42], o[t,60]-o[t,61], o[t-1,60]-o[t-1,61], o[t,7:10], o[t,10:14])
print('synth vs recorded |diff| per field:', {k: float(np.abs(s_[v]-o[t][v]).max().round(4)) for k,v in OBS_FIELDS.items()})
```