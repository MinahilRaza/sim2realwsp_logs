HYPOTHESIS: The target pot is about 20% larger and heavier, with handles 2.8 cm higher and 1.4 cm further out. The approach brings the open fingers onto the raised rim or bar loop about 5 cm inside the bar, and the policy then pushes down and outward (or sideways) at the same time. With the fingers pressed down against a heavy pot that does not slide, friction holds the gripper parked and open for the rest of the episode.

At the stalled target states the policy is not passive; it commands strong motion that never happens. Robot0 commands about 31 mm/step of target offset outward and 25 mm/step downward. Robot1 commands 25 mm/step sideways and 13 mm/step downward. In training, at the same relative position the commands are similar but smaller, and the gripper keeps moving. This supports the friction-jam story: the downward push loads the contact, so the lateral command cannot move the gripper. A gate that removes the descent drive when the gripper is low, over the pot and open should unload the contact and let the existing lateral command carry the gripper to the bar.

I'll check two things for the stored radius gate (k2=3, k4=0.5). First, at the stalled target states it should turn the command from down to up while keeping a substantial outward or lateral component. Second, it should fire rarely in successful training approaches and never during holds (closed gripper). If the gated command still points down, or the gate fires broadly in training, I'll revise the gate.

```python
gate_rh, k2_, k4_ = make_gate_tf_pre()
def cart_from_a(O, a_r, r):
    q = O[:, cs[r][0]]; J = jac6(q, r); v = np.einsum('nij,nj->ni', J[:, :3], 0.05*a_r)
    return np.einsum('naj,nj->na', potaxes(O, r), v)
def gated_out(W_, O_, gs_):
    x, pre0, h0, pre1, h1, out = policy_forward(W_, O_); out = np.asarray(out).copy()
    gate, k2, k4 = gs_
    for r in (0,1):
        G = gate(O_, r); out[:, 8*r+1] -= k2*G; out[:, 8*r+3] -= k4*G
    return np.clip(out, -1, 1)
for r in (0,1):
    st_tg = [p for p in stall_sel(Otg, r, 60, 499) if p[2] < 0.002]
    Os_ = np.stack([Otg[e, t] for e, t, _ in st_tg])
    a0_ = np.clip(np.asarray(policy_act(Wo, Os_)), -1, 1)[:, 8*r:8*r+7]
    a1_ = gated_out(Wo, Os_, (gate_rh, k2_, k4_))[:, 8*r:8*r+7]
    v0_ = cart_from_a(Os_, a0_, r)*1000; v1_ = cart_from_a(Os_, a1_, r)*1000
    print(f"r{r} stall n={len(Os_)} gate on frac {np.mean(gate_rh(Os_, r)>0.5):.2f} | cmd orig out/side/up {np.round(np.median(v0_,0),1)} -> gated {np.round(np.median(v1_,0),1)}; frac gated up>0 {np.mean(v1_[:,2]>0):.2f}, out>0 {np.mean(v1_[:,0]>0):.2f}")
# gate activity in recorded data
for nm_, Oarr, D in [('TRAIN', Otr, tr), ('TARGET', Otg, tg)]:
    for r in (0,1):
        Gt = np.stack([gate_rh(Oarr[:, t], r) for t in range(500)], 1)   # (E,500)
        succ_ = D['success'].astype(bool)
        print(f"{nm_} r{r}: gate>0.5 frac t<60 {np.mean(Gt[:, :60]>0.5):.3f} (succ eps {np.mean(Gt[succ_, :60]>0.5):.3f}, fail eps {np.mean(Gt[~succ_, :60]>0.5) if (~succ_).any() else np.nan:.3f}) | t>=100 {np.mean(Gt[:, 100:]>0.5):.3f} | eps with any gate t<60 {np.mean((Gt[:, :60]>0.5).any(1)):.2f}")
```