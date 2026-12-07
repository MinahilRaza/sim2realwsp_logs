HYPOTHESIS: the policy reads the task phase/gripper timing from the joint-velocity pattern; the target arm (kp≈20 vs 50, 2-step delay) produces 0.72× velocities, out of the training range, so the policy closes too high and off-centre; the velocity rescale fixes the timing, and a closed-loop replay model will be used to judge lateral precision and compare alternatives.

The quaternion conventions are now exact: the recorded eef_quat equals the DH chain product of per-link quaternions (dot product 1.0 in every sample, no sign flips), eef_quat_site is the w≥0 quaternion of R_eef·Rz(−90°), and milk_to_eef_quat is inv(eef_{t−1})·milk_{t−1} normalised to w≥0. I rebuild the replay with the chain quaternion and re-validate against the recorded training and target trajectories (eef error over the first 60 steps and commit step/height/lateral error). Good agreement would make the model usable for comparing edits in closed loop during the approach.

```python
def replay(Wp, obs0, env, T=120, Wmod=None):
    P=ENV[env]; Phi,Gam=step_mats(P['kp'],P['kd'])
    q=obs0[jp].copy(); v=np.zeros(7); f=obs0[gq][0]; dfp=0.0
    milk=obs0[mp].copy(); mquat=obs0[mq].copy(); q0=q.copy()
    acts=[]; obs_list=[]; hist_a=[]; q_hist=[]
    prev=None; acc=np.zeros(7); gqvel=np.zeros(2)
    for t in range(T):
        p,Re=eef_from_q(q); qe=chain_quat(q); qs=R_to_quat(quat_to_R(qe)@R_SITE)
        ob=np.zeros(64)
        if prev is not None:
            pp,Rp,qp=prev; ob[m2e]=Rp.T@(milk-pp); rq=qmul(qinv(qp),mquat); ob[OBS_FIELDS['milk_to_eef_quat']]=rq if rq[3]>=0 else -rq
        ob[mp]=milk; ob[mq]=mquat; ob[jp]=q; ob[OBS_FIELDS['joint_pos_cos']]=np.cos(q); ob[OBS_FIELDS['joint_pos_sin']]=np.sin(q)
        ob[jv]=v; ob[ja]=acc; ob[ep_pos]=p; ob[OBS_FIELDS['eef_quat']]=qe; ob[OBS_FIELDS['eef_quat_site']]=qs
        ob[gq]=[f,-0.988*f]; ob[OBS_FIELDS['gripper_qvel']]=gqvel
        obs_list.append(ob); a=policy_act(Wp,ob[None])[0]; acts.append(a); hist_a.append(a); q_hist.append(q.copy())
        k=t-P['d']; qstar=(q_hist[k]+0.05*hist_a[k][:7]) if k>=0 else q0
        qn=Phi[0,0]*q+Phi[0,1]*v+Gam[0]*qstar; vn=Phi[1,0]*q+Phi[1,1]*v+Gam[1]*qstar
        acc=P['kp']*(qstar-qn)-P['kd']*vn
        kf=t-P['fd']; s=np.sign(hist_a[kf][7]) if kf>=0 else 0.0
        dfn=P['rho']*dfp+P['kap']*s; fn=np.clip(f+dfn,0.0,0.04); dfn=fn-f
        gqvel=np.array([dfn,-0.988*dfn])*20
        prev=(p,Re,qe); q,v,f,dfp=qn,vn,fn,dfn
    return np.array(obs_list),np.array(acts)
print('TRAIN replay vs recorded: (ep, eef err @20,@40,@60, rec commit, dz, sim commit, dz, dxy)')
for r in compare('train',tr['obs'],tr['actions'],range(12),W): print(r)
print('TARGET replay vs recorded:')
for r in compare('target',tg['obs'],tg['actions'],range(12),W): print(r)
```