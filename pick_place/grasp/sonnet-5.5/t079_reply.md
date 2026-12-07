HYPOTHESIS: The target gripper's command slews about 3x more slowly. The policy starts the carry through joint-velocity positive feedback on arm time, so the arm moves off about 5–7 steps after the close command, before the slow fingers reach the carton. Releases are likewise delayed by the slow command unwind.

The data support a simple grasp-phase surrogate. The joint-velocity observation matches 20·Δq per step (correlation 0.92, ratio 1.03). Joint acceleration matches 13.2·Δvelocity (correlation 0.993). The fitted per-joint dynamics explain 94–98% of variance in both environments, with near-identical steady-state gains, so the arm itself is unchanged. A local Jacobian per episode predicts grip-site motion with R² ≥ 0.994. I will now build the surrogate: policy actions → fitted joint dynamics → Jacobian → grip-site position, with observations rebuilt each step (one-step-lagged carton offset). The gripper is modelled as a command integrator at the target's 0.0024 m/step slew; the carton is fixed, and contact occurs when the commanded gap reaches the episode's carton width. Before using it to compare fixes, I will validate it: started 3 steps before the close command in each target episode with the original weights, it should reproduce the recorded hand displacements at +8 and +14 steps (run 63), in particular the early carry in seeds 0, 9, 10, 14 and 18 and its absence in seeds 1 and 13. Good agreement makes it usable for comparing E1, anticipation and combinations. Poor agreement means abandoning it.

```python
Atg=np.array([0.814,0.871,0.85,0.794,0.824,0.83,0.821]); Btg=np.array([0.0258,0.0184,0.0215,0.0318,0.0245,0.0236,0.0243])
def contact_width(i):
    # target grasp onset gap if exists, else matched train episode grasp gap, else 0.049
    gs=tg['phase_first_step'][i,1]
    if gs>=0: return tg['obs'][i,gs,60]-tg['obs'][i,gs,61]
    j=int(np.where(tr['seed']==tg['seed'][i])[0][0]); gs=tr['phase_first_step'][j,1]
    return (tr['obs'][j,gs,60]-tr['obs'][j,gs,61]) if gs>=0 else 0.049
def surrogate(Wx,i,ts,n=30,rate=0.0024):
    o=tg['obs'][i]; q=o[ts,14:21].copy(); dq=o[ts,14:21]-o[ts-1,14:21]; v_prev=o[ts,35:42].copy()
    sl=slice(max(ts-25,1),min(ts+35,499)); DQ=o[sl,14:21]-o[sl.start-1:sl.stop-1,14:21]; DE=o[sl,49:52]-o[sl.start-1:sl.stop-1,49:52]
    J,*_=lstsq(DQ,DE,rcond=None)
    eef=o[ts,49:52].copy(); eef_prev=o[ts-1,49:52].copy(); R=quat2mat(o[ts,52:56]); milk=o[ts,7:10]
    gap=o[ts,60]-o[ts,61]; gt=gap; wc=contact_width(i); contact=False; obs=o[ts].copy()
    traj=[];tcontact=None
    for t in range(n):
        ob=obs.copy()
        ob[0:3]=R.T@(milk-eef_prev); ob[14:21]=q; ob[21:28]=np.cos(q); ob[28:35]=np.sin(q)
        v=20*dq; ob[35:42]=v; ob[42:49]=13.2*(v-v_prev); ob[49:52]=eef
        a=policy_act(Wx,ob[None])[0]
        # gripper
        gprev=gap
        gt=np.clip(gt-rate*np.sign(a[7]),0,0.08)
        if contact: gap=max(gt,wc)
        else:
            gap=gt
            if gt<=wc: gap=wc; contact=True; tcontact=t
        ob_next_qvel=(gap-gprev)*20
        obs[60]=gap/2; obs[61]=-gap/2; obs[62]=ob_next_qvel/2; obs[63]=-ob_next_qvel/2
        # arm
        v_prev=v; dq=Atg*dq+Btg*0.05*np.clip(a[:7],-1,1); q=q+dq
        eef_prev=eef.copy(); eef=eef+J.T@dq if J.shape==(7,3) else eef+dq@J
        traj.append((eef.copy(),gap,a[7]))
    return traj,tcontact,R
# validation vs recorded target displacement (start ts=t0-3)
print('seed | recorded gripper-frame disp +8/+14 | surrogate orig +8/+14 | surrogate contact step')
for i in range(20):
    t0=first_close(tg,i)
    if t0 is None: continue
    o=tg['obs'][i]; R=quat2mat(o[t0,52:56])
    rec8=R.T@(o[t0+8,49:52]-o[t0,49:52])*100; rec14=R.T@(o[t0+14,49:52]-o[t0,49:52])*100
    traj,tc,_=surrogate(W,i,t0-3,n=20)
    e0=traj[2][0]; s8=R.T@(traj[10][0]-e0)*100; s14=R.T@(traj[16][0]-e0)*100
    print(f" s{tg['seed'][i]:2d} rec {np.round(rec8,1)} / {np.round(rec14,1)} | sur {np.round(s8,1)} / {np.round(s14,1)} | contact {tc}")
```