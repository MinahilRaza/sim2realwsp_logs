HYPOTHESIS: the target environment applies the policy's commands after a 2-step delay with roughly half the arm stiffness; the policy therefore acts on a stale state with under-sized corrections, and the slow, sagging arm drifts into the stall posture.

The arm model says that for the same command the kp 25-32 arm moves 0.54-0.67x as far in the first step and 0.72-0.81x at steady state, with half to 0.64x the static torque. So compensating the weaker arm needs an output gain of about 1.3-1.6 on the unsaturated components, and clipping limits what can be restored on saturated joints. For the delay, the policy reads many kinematic channels that all move together, so anticipation means shifting those channels by their kinematic lead over 2 steps. I'll build that lead map from physical kinematics: regress each kinematic channel's one-step change on the joint position change, then lead = τ·J·v. I'll test offline whether feeding the policy the leaded state brings its output closer to π(o_{t+2}), which is what a delay-compensated policy should output.

```python
Kn = ['joint_pos','joint_pos_cos','joint_pos_sin','eef_pos','eef_quat','eef_quat_site','handle_to_eef_pos','door_to_eef_pos']
Kidx = np.concatenate([np.arange(OBS_FIELDS[n].start, OBS_FIELDS[n].stop) for n in Kn])
Oall = np.concatenate([tr['obs'], tg['obs']])         # [120,500,64]
dQ = (Oall[:,1:,14:21]-Oall[:,:-1,14:21]).reshape(-1,7)
dO = (Oall[:,1:,:]-Oall[:,:-1,:]).reshape(-1,64)
# kinematic jacobian per channel: dO_c ~= J_c dq   (no intercept)
J = np.zeros((64,7)); r2=np.zeros(64)
for c in Kidx:
    coef,res,_,_ = np.linalg.lstsq(dQ, dO[:,c], rcond=None)
    J[c]=coef; pred=dQ@coef; r2[c]=1-((dO[:,c]-pred)**2).sum()/((dO[:,c]-dO[:,c].mean())**2).sum()
for n in Kn:
    sl=OBS_FIELDS[n]; print(f'{n:18s} R2 of 1-step dO ~ J dq:', r2[sl].round(2))
def lead_obs(O, tau):
    # O [...,64]; shift kinematic channels by tau * J @ joint_vel   (joint_vel rad/s; tau seconds)
    Z=O.copy()
    v=O[...,35:42]
    Z[...,:] += 0   
    Z = Z + tau*(v@J.T)
    return Z
Pa = P_tg   # pi(o_t) clipped on target data
for tau in [0.0,0.05,0.1,0.15,0.2,0.3]:
    Pl = policy_out_clip(lead_obs(O_tg,tau))
    e2 = np.abs(Pl[:,:-2,:7]-P_tg[:,2:,:7]).mean((0,1))
    e3 = np.abs(Pl[:,:-3,:7]-P_tg[:,3:,:7]).mean((0,1))
    print(f'tau={tau:.2f}  mean|pi(lead o_t)-pi(o_t+2)| per joint', e2.round(3), 'avg', e2.mean().round(4), ' vs o_t+3 avg', e3.mean().round(4))
```