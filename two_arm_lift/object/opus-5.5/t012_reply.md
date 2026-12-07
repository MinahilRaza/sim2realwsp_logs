HYPOTHESIS: The target pot's body is larger (centre +1.4 cm, handles/rim +2.8 cm and 1.4 cm further out). The policy's mostly absolute approach jams the open grippers on the handle loop, and its absolute hold height leaves the taller pot's bottom marginal at the 10 cm threshold.

A simple per-joint linear free-space model (dq_{t+1} = α·dq_t + β·a_t) fits the first steps well (R² 0.93–1.0 for most joints). A full closed-loop model rollout would also need quaternion and velocity observations, so I'll defer it. First I'll quantify how far the network is from translation-equivariant, which tells me which input pathways a translation-consistent edit must touch. On recorded training states from the approach phase (steps 10–40), I'll compare commanded grip-site motion under counterfactual inputs. (a) Translate only the object inputs +2.8 cm up. (b) Translate only the robot's perceived eef pos by +2.8 cm. (c) Translate only its joint angles by the Jacobian-equivalent amount. (d) Translate everything together. An equivariant policy gives (d) ≈ 0 and (a) ≈ −[(b)+(c)]. The relative sizes of (b) and (c) show whether the network locates its gripper from eef_pos or from joint angles.

```python
def fk_full(q, params):
    yaw, bx, by, bz, tool = params
    T = np.broadcast_to(np.eye(4), q.shape[:-1]+(4,4)).copy()
    for i in range(7):
        T = T @ dh(A_[i], D_[i], AL[i], q[...,i])
    Rb = np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
    R = Rb @ T[..., :3, :3]
    p = (Rb @ (T[..., :3, 3] + T[..., :3, :3] @ np.array([0,0,tool]))[...,None])[...,0] + np.array([bx,by,bz])
    return p, R
def jac6(q, params, eps=1e-6):
    p0, R0 = fk_full(q, params); J = np.zeros(q.shape[:-1]+(6,7))
    for j in range(7):
        dq = np.zeros(7); dq[j]=eps
        p1, R1 = fk_full(q+dq, params)
        J[..., :3, j] = (p1-p0)/eps
        dR = R1 @ np.swapaxes(R0,-1,-2)
        J[..., 3, j] = (dR[...,2,1]-dR[...,1,2])/2/eps; J[..., 4, j]=(dR[...,0,2]-dR[...,2,0])/2/eps; J[..., 5, j]=(dR[...,1,0]-dR[...,0,1])/2/eps
    return J
def dq_for(q, params, dp):
    J = jac6(q, params)
    tw = np.concatenate([dp, np.zeros(dp.shape[:-1]+(3,))], -1)
    return (np.linalg.pinv(J) @ tw[...,None])[...,0]
def shift_robot(O, r, dp):  # perceive robot r's eef moved by dp (world), via joints
    O = O.copy(); qs = slice(19+50*r, 26+50*r)
    q = O[..., qs]; dq = dq_for(q, fkp[r], np.broadcast_to(dp, q.shape[:-1]+(3,)))
    qn = q+dq
    O[..., qs] = qn; O[..., 26+50*r:33+50*r] = np.cos(qn); O[..., 33+50*r:40+50*r] = np.sin(qn)
    return O
def shift_eefpos(O, r, dp):
    O=O.copy(); O[..., 54+50*r:57+50*r] += dp; O[..., 13+3*r:16+3*r] -= dp; return O
def shift_objects(O, dp):
    O=O.copy(); O[...,0:3]+=dp; O[...,7:10]+=dp; O[...,10:13]+=dp; O[...,13:16]+=dp; O[...,16:19]+=dp; return O
W = current_weights()
def cmdcart(O, act, r):
    q = O[..., 19+50*r:26+50*r]
    return fk_world(q+0.05*act[..., 8*r:8*r+7], fkp[r]) - fk_world(q, fkp[r])
Os = Ro[:, 10:40].reshape(-1,119)
a_base = policy_act(W, Os)
dz = np.array([0,0,0.028])
cases = {'objects+dz': shift_objects(Os, dz), 'eefpos0+dz': shift_eefpos(Os,0,dz), 'joints0+dz': shift_robot(Os,0,dz),
         'all(obj+both robots)': shift_robot(shift_robot(shift_eefpos(shift_eefpos(shift_objects(Os,dz),0,dz),1,dz),0,dz),1,dz)}
for k,Oc in cases.items():
    ac = policy_act(W, Oc)
    for r in [0,1]:
        d = cmdcart(Oc, ac, r) - cmdcart(Os, a_base, r)
        print(f'{k:22s} robot{r} mean dcmd (x,y,z) mm', (d.mean(0)*1000).round(2), ' grip action change', (ac[:,8*r+7]-a_base[:,8*r+7]).mean().round(3))
```