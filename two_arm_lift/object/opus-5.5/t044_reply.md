HYPOTHESIS: The target pot is ~20% larger (handles 1.4 cm further out, 2.8 cm higher in absolute terms). The policy's approach and hold set-points are anchored mainly to its own proprioceptive/absolute frame rather than to the perceived handle, so it wedges on the rim/loop without closing and lifts the bottom only marginally above 10 cm.

The FK model reproduces eef positions to 0.03 mm median, so I can perturb the robot state consistently: joints via the 6-D Jacobian pseudo-inverse with zero rotation, plus eef_pos and g2h. Realized joint motion per step is only ~10% of the commanded offset, so the controller behaves like a velocity loop. I will now measure the causal gain matrices dv/dδ, where v is the commanded Cartesian eef motion J·0.05·a, in pot-frame (out, lat, up) coordinates. I do this for 1 cm displacements of (i) the handle (goal), (ii) the robot itself, and (iii) the whole pot, on approach-phase observations. If G_goal is much weaker than −G_robot, especially in "out" and "up", that confirms the absolute-set-point explanation and says which pathway to correct.

```python
cs = {r:(sl('robot%d_joint_pos'%r), sl('robot%d_joint_pos_cos'%r), sl('robot%d_joint_pos_sin'%r), sl('robot%d_eef_pos'%r)) for r in (0,1)}
def potaxes(O, r):
    h = O[:, sl('handle%d_xpos'%r)]; p = O[:, sl('pot_pos')]
    d = (h-p)[:, :2]; out = d/np.linalg.norm(d,axis=1,keepdims=True)
    ex = np.concatenate([out, np.zeros((len(O),1))],1)
    ey = np.concatenate([-out[:,1:2], out[:,0:1], np.zeros((len(O),1))],1)
    ez = np.tile([0,0,1.0],(len(O),1))
    return np.stack([ex,ey,ez],1)  # (n,3 axes,3)
def set_q(O, r, q):
    O = O.copy(); jp, jc, js, _ = cs[r]; O[:, jp] = q; O[:, jc] = np.cos(q); O[:, js] = np.sin(q); return O
def pert(O, r, kind, d):  # d: (n,3) world displacement
    O = O.copy()
    if kind == 'goal':
        O[:, sl('handle%d_xpos'%r)] += d; O[:, sl('gripper%d_to_handle%d'%(r,r))] += d
    elif kind == 'robot':
        jp = cs[r][0]; q = O[:, jp]; J = jac6(q, r)
        dq = np.einsum('nij,nj->ni', np.linalg.pinv(J), np.concatenate([d, np.zeros_like(d)],1))
        O = set_q(O, r, q+dq); O[:, cs[r][3]] += d; O[:, sl('gripper%d_to_handle%d'%(r,r))] -= d
    elif kind == 'pot':
        O[:, sl('pot_pos')] += d
        for k in (0,1):
            O[:, sl('handle%d_xpos'%k)] += d; O[:, sl('gripper%d_to_handle%d'%(k,k))] += d
    elif kind == 'potpos':
        O[:, sl('pot_pos')] += d
    return O
Wo = {n: load_original(n) for n in NAMES}
def cmdv(W, O, r):
    a = policy_act(W, O); a = np.asarray(a)
    q = O[:, cs[r][0]]; J = jac6(q, r)[:, :3]
    return np.einsum('nij,nj->ni', J, 0.05*a[:, 8*r:8*r+7]), a[:, 8*r+7]
def gains(W, O, r, kinds=('goal','robot','pot','potpos'), eps=0.01):
    ax = potaxes(O, r); res = {}
    for k in kinds:
        G = np.zeros((3,3)); Gg = np.zeros(3)
        for i in range(3):
            d = eps*ax[:, i]
            vp, gp = cmdv(W, pert(O, r, k, d), r); vm, gm = cmdv(W, pert(O, r, k, -d), r)
            dv = (vp-vm)/(2*eps)  # world, per m
            G[:, i] = np.median(np.einsum('naj,nj->na', ax, dv), 0)   # in pot frame
            Gg[i] = np.median((gp-gm)/(2*eps))
        res[k] = (G, Gg)
    return res
rng = np.random.default_rng(0)
Ofail = Otg[~S_tg, 5:40].reshape(-1,119); Otrap = Otr[:, 5:30].reshape(-1,119)[rng.choice(100*25, 700, replace=False)]
for name, O in [('TARGET fail steps5-40', Ofail), ('TRAIN steps5-30', Otrap)]:
    for r in (0,1):
        res = gains(Wo, O, r)
        print(f"== {name} robot{r}: dv(out,lat,up per step, m)/dδ(out,lat,up, m); rows=v comps")
        for k,(G,Gg) in res.items():
            print(f"  {k:6s} G=", np.round(G,3).tolist(), " dgrip/dδ", np.round(Gg,1))
```