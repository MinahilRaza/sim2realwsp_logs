HYPOTHESIS: the policy reads the task phase/gripper timing from the joint-velocity pattern; the target arm (kp≈20 vs 50, 2-step delay) produces 0.72× velocities, out of the training range, so the policy closes too high and off-centre; the velocity rescale fixes the timing, and a closed-loop replay model will be used to judge lateral precision and compare alternatives.

The replay still drifts by ~2 cm within 20 steps in training, so some generated input or the dynamics is off early in the episode. I will separate the two: (1) feed the recorded joint states into my observation generator and compare every field with the recorded observation (field-wise max error), and (2) run the dynamics open-loop with the recorded actions and compare joint positions/velocities over the first 60 steps. Whichever shows a large discrepancy is the part to fix; if both are accurate, the drift is genuine closed-loop sensitivity (chaotic bang-bang policy), in which case the replay can only be used statistically.

```python
def gen_obs_from_rec(o_rec,e,t,env):
    """generate observation at step t from recorded q,v,f and recorded milk, using recorded step t-1 eef for lag fields"""
    q=o_rec[e,t,jp]; v=o_rec[e,t,jv]; f=o_rec[e,t,gq][0]
    p,Re=eef_from_q(q); qe=chain_quat(q); qs=R_to_quat(quat_to_R(qe)@R_SITE); ob=np.zeros(64)
    if t>0:
        qp=o_rec[e,t-1,jp]; pp,Rp=eef_from_q(qp); qpq=chain_quat(qp); milk_prev=o_rec[e,t-1,mp]; mq_prev=o_rec[e,t-1,mq]
        ob[m2e]=Rp.T@(milk_prev-pp); rq=qmul(qinv(qpq),mq_prev); ob[OBS_FIELDS['milk_to_eef_quat']]=rq if rq[3]>=0 else -rq
    ob[mp]=o_rec[e,t,mp]; ob[mq]=o_rec[e,t,mq]; ob[jp]=q; ob[OBS_FIELDS['joint_pos_cos']]=np.cos(q); ob[OBS_FIELDS['joint_pos_sin']]=np.sin(q)
    ob[jv]=v; ob[ja]=o_rec[e,t,ja]; ob[ep_pos]=p; ob[OBS_FIELDS['eef_quat']]=qe; ob[OBS_FIELDS['eef_quat_site']]=qs
    ob[gq]=[f,-0.988*f]; ob[OBS_FIELDS['gripper_qvel']]=o_rec[e,t,OBS_FIELDS['gripper_qvel']]
    return ob
errs={k:0 for k in OBS_FIELDS}; errs_norm={k:0 for k in OBS_FIELDS}
for e in range(0,100,10):
    for t in range(1,150,7):
        ob=gen_obs_from_rec(tr['obs'],e,t,'train'); d=np.abs(ob-tr['obs'][e,t]); dn=np.abs(normalize(ob)-normalize(tr['obs'][e,t]))
        for k,v in OBS_FIELDS.items(): errs[k]=max(errs[k],d[v].max()); errs_norm[k]=max(errs_norm[k],dn[v].max())
print('max abs error of generated obs fields vs recorded (raw / normalised):'); 
for k in OBS_FIELDS: print(f'  {k:18s} {errs[k]:.5f}  {errs_norm[k]:.3f}')
# open-loop dynamics check with recorded actions
def openloop(o_rec,a_rec,e,env,T=80):
    P=ENV[env]; Phi,Gam=step_mats(P['kp'],P['kd']); q=o_rec[e,0,jp].copy(); v=np.zeros(7); q0=q.copy(); qh=[]; qs_=[]; vs_=[]
    for t in range(T):
        qh.append(q.copy()); qs_.append(q.copy()); vs_.append(v.copy()); k=t-P['d']; qstar=(qh[k]+0.05*a_rec[e,k,:7]) if k>=0 else q0
        q,v=Phi[0,0]*q+Phi[0,1]*v+Gam[0]*qstar, Phi[1,0]*q+Phi[1,1]*v+Gam[1]*qstar
    return np.array(qs_),np.array(vs_)
for env,o_rec,a_rec in [('train',tr['obs'],tr['actions']),('target',tg['obs'],tg['actions'])]:
    eq=[];ev=[];ee=[]
    for e in range(10):
        qs_,vs_=openloop(o_rec,a_rec,e,env); eq.append(np.abs(qs_-o_rec[e,:80,jp]).max(1)); ev.append(np.abs(vs_-o_rec[e,:80,jv]).max(1))
        ee.append([np.linalg.norm(eef_from_q(qs_[t])[0]-o_rec[e,t,ep_pos]) for t in range(80)])
    eq=np.array(eq);ev=np.array(ev);ee=np.array(ee)
    print(f'{env} open-loop (recorded actions): max|dq| at t=20,40,60,79: {eq[:,20].mean():.4f} {eq[:,40].mean():.4f} {eq[:,60].mean():.4f} {eq[:,79].mean():.4f} | max|dv|: {ev[:,20].mean():.4f} {ev[:,40].mean():.4f} | eef err: {ee[:,20].mean():.4f} {ee[:,40].mean():.4f} {ee[:,60].mean():.4f}')
```