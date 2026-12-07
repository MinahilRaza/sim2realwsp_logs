HYPOTHESIS: the policy reads the task phase/gripper timing from the joint-velocity pattern; the target arm (kp≈20 vs 50, 2-step delay) produces 0.72× velocities, out of the training range, so the policy closes too high and off-centre; the velocity rescale fixes the timing, and a closed-loop replay model will be used to judge lateral precision and compare alternatives.

The finger dynamics are a first-order velocity model: training Δf_t = 0.86·Δf_{t−1} − 0.00076·sign(a7_t) (immediate), target Δf_t = 0.69·Δf_{t−1} − 0.00097·sign(a7_{t−2}) (2-step delay), both with R²≈0.87, so the gripper shares the command delay. I now assemble the replay model from these fitted parts (impedance arm with fitted kp/kd/delay, exact FK, lagged relative observations, end-of-step acceleration, finger ARX; carton static, no contact) and validate it by replaying the ORIGINAL policy from the recorded initial states in both environments, comparing eef position error over the first 60 steps, and commit time/height/lateral error against the recorded values. Agreement within a few steps and ~1 cm would make the model trustworthy for the approach phase; large deviations would mean it can only be used qualitatively.

```python
def R_to_quat(R):
    # returns xyzw with w>=0
    t=np.trace(R)
    if t>0: s=np.sqrt(t+1)*2; w=s/4; x=(R[2,1]-R[1,2])/s; y=(R[0,2]-R[2,0])/s; z=(R[1,0]-R[0,1])/s
    else:
        i=np.argmax(np.diag(R))
        if i==0: s=np.sqrt(1+R[0,0]-R[1,1]-R[2,2])*2; w=(R[2,1]-R[1,2])/s; x=s/4; y=(R[0,1]+R[1,0])/s; z=(R[0,2]+R[2,0])/s
        elif i==1: s=np.sqrt(1+R[1,1]-R[0,0]-R[2,2])*2; w=(R[0,2]-R[2,0])/s; x=(R[0,1]+R[1,0])/s; y=s/4; z=(R[1,2]+R[2,1])/s
        else: s=np.sqrt(1+R[2,2]-R[0,0]-R[1,1])*2; w=(R[1,0]-R[0,1])/s; x=(R[0,2]+R[2,0])/s; y=(R[1,2]+R[2,1])/s; z=s/4
    q=np.array([x,y,z,w]); return q if w>=0 else -q
Rz=lambda th: np.array([[np.cos(th),-np.sin(th),0],[np.sin(th),np.cos(th),0],[0,0,1]])
R_OFF=Rz(-np.pi/4); R_SITE=Rz(-np.pi/2)
def eef_from_q(q):
    T=fk_flange(q); R=T[:3,:3]; p=base_off+R@tool+T[:3,3]; Re=R@R_OFF
    return p,Re
# check quaternion sign conventions in data
qe_all=tr['obs'][:5,::10,OBS_FIELDS['eef_quat']].reshape(-1,4); print('eef_quat w sign: min w', qe_all[:,3].min().round(3), ' milk_quat w min', tr['obs'][:5,::10,mq].reshape(-1,4)[:,3].min().round(3), ' m2e quat w min', tr['obs'][:5,5::10,OBS_FIELDS['milk_to_eef_quat']].reshape(-1,4)[:,3].min().round(3))
ENV={'train':dict(kp=49.8,kd=15.58,d=0,rho=0.858,kap=-0.00076,fd=0),'target':dict(kp=19.8,kd=7.41,d=2,rho=0.695,kap=-0.00097,fd=2)}
def replay(Wp, obs0, env, T=120):
    """replay policy Wp from recorded first observation obs0 (64,) in environment env; returns obs trajectory and actions"""
    P=ENV[env]; Phi,Gam=step_mats(P['kp'],P['kd'])
    q=obs0[jp].copy(); v=np.zeros(7); f=obs0[gq][0]; dfp=0.0
    milk=obs0[mp].copy(); mquat=obs0[mq].copy()
    acts=[]; obs_list=[]; hist_a=[]
    prev_eef=None; acc=np.zeros(7); gqvel=np.zeros(2)
    for t in range(T):
        p,Re=eef_from_q(q); qe=R_to_quat(Re); qs=R_to_quat(Re@R_SITE)
        ob=np.zeros(64)
        if prev_eef is not None:
            pp,Rp,qp=prev_eef; ob[m2e]=Rp.T@(milk-pp); rq=qmul(qinv(qp),mquat); ob[OBS_FIELDS['milk_to_eef_quat']]=rq if rq[3]>=0 else -rq
        ob[mp]=milk; ob[mq]=mquat; ob[jp]=q; ob[OBS_FIELDS['joint_pos_cos']]=np.cos(q); ob[OBS_FIELDS['joint_pos_sin']]=np.sin(q)
        ob[jv]=v; ob[ja]=acc; ob[ep_pos]=p; ob[OBS_FIELDS['eef_quat']]=qe; ob[OBS_FIELDS['eef_quat_site']]=qs
        ob[gq]=[f,-0.988*f]; ob[OBS_FIELDS['gripper_qvel']]=gqvel
        obs_list.append(ob); a=policy_act(Wp,ob[None])[0]; acts.append(a); hist_a.append(a)
        # dynamics
        k=t-P['d']; 
        if k>=0: a_eff=hist_a[k]; qstar=q_hist[k]+0.05*a_eff[:7] if P['d']>0 else q+0.05*a[:7]
        else: a_eff=None; qstar=q0.copy()
        if t==0: q_hist=[q.copy()]; q0=q.copy()
        else: q_hist.append(q.copy())
        if P['d']>0: qstar=(q_hist[k]+0.05*hist_a[k][:7]) if k>=0 else q0
        else: qstar=q+0.05*a[:7]
        qn=Phi[0,0]*q+Phi[0,1]*v+Gam[0]*qstar; vn=Phi[1,0]*q+Phi[1,1]*v+Gam[1]*qstar
        acc=P['kp']*(qstar-qn)-P['kd']*vn
        kf=t-P['fd']; s=np.sign(hist_a[kf][7]) if kf>=0 else 0.0
        dfn=P['rho']*dfp+P['kap']*s; fn=np.clip(f+dfn,0.0,0.04); dfn=fn-f
        gqvel=np.array([dfn,-0.988*dfn])*20
        prev_eef=(p,Re,qe); q,v,f,dfp=qn,vn,fn,dfn
    return np.array(obs_list),np.array(acts)
# validation on training episodes (original policy)
def compare(env,o_rec,a_rec,eps,Wp,T=110):
    rows=[]
    for e in eps:
        ob,ac=replay(Wp,o_rec[e,0],env,T)
        err=np.linalg.norm(ob[:,ep_pos]-o_rec[e,:T,ep_pos],axis=1)
        c_rec=first_commit(a_rec[e]); c_sim=first_commit(ac)
        dz=lambda O,t: O[t,ep_pos][2]-O[t,mp][2]; dxy=lambda O,t: np.linalg.norm(O[t,ep_pos][:2]-O[t,mp][:2])
        rows.append((e, round(float(err[20]),4), round(float(err[40]),4), round(float(err[min(60,T-1)]),4), c_rec, round(float(dz(o_rec[e],c_rec)),3) if c_rec>=0 else None, c_sim, round(float(dz(ob,c_sim)),3) if c_sim>=0 else None, round(float(dxy(ob,c_sim)),3) if c_sim>=0 else None))
    return rows
print('TRAIN replay vs recorded: (ep, eef err @20,@40,@60, rec commit, dz, sim commit, dz, dxy)')
for r in compare('train',tr['obs'],tr['actions'],range(10),W): print(r)
```