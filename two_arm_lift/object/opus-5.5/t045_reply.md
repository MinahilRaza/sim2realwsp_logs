HYPOTHESIS: The target pot is ~20% larger, so the handles are 1.4 cm further out and 2.8 cm higher. The policy never learned to read handle height (its vertical command barely responds to the goal's height) and instead uses set-points anchored to its own proprioceptive state. It therefore comes in too low and too far inward, wedges a finger on the higher rim, never closes, and later holds the bottom marginally low.

Run 44 gives the key causal fact. Moving the handle up by 1 cm changes the vertical eef command by only +0.01/−0.002 (r0/r1) per m, about zero, whereas out/lat goal gains are 0.28-0.52. The vertical motion is instead scheduled by the out-coordinate (rows "up" vs column "out": −0.12 for goal, +0.24 for robot). In training the handle height never varied, so the network has no height feedback. The robot's own state (perceived position), by contrast, strongly drives the commands and the gripper (−15/m for robot-up). The natural repair is therefore on the input side: make each robot perceive itself, and the pot, as in the training geometry (translate perceived robot r by −Δ_r, with Δ_r = 1.4 cm out + 2.8 cm up). Before choosing how to implement this, I need to know which input fields carry the "robot position" signal, so I will decompose the robot and goal gains into eef_pos-only, joints-only (pos/cos/sin), g2h-only and handle_xpos-only contributions. If eef_pos and g2h dominate, a linear W0/b0 edit is almost exact; if joints dominate, I need a Jacobian-based shift.

```python
def pert2(O, r, kind, d):
    O = O.copy()
    if kind == 'eef':   O[:, cs[r][3]] += d
    elif kind == 'g2h': O[:, sl('gripper%d_to_handle%d'%(r,r))] += d
    elif kind == 'hpos': O[:, sl('handle%d_xpos'%r)] += d
    elif kind == 'joints':
        jp = cs[r][0]; q = O[:, jp]; J = jac6(q, r)
        dq = np.einsum('nij,nj->ni', np.linalg.pinv(J), np.concatenate([d, np.zeros_like(d)],1))
        O = set_q(O, r, q+dq)
    elif kind == 'jpos_only':
        jp = cs[r][0]; q = O[:, jp]; J = jac6(q, r)
        dq = np.einsum('nij,nj->ni', np.linalg.pinv(J), np.concatenate([d, np.zeros_like(d)],1))
        O[:, jp] = q+dq
    return O
def gains2(W, O, r, kinds, eps=0.01, fn=pert2):
    ax = potaxes(O, r); res = {}
    for k in kinds:
        G = np.zeros((3,3)); Gg = np.zeros(3)
        for i in range(3):
            d = eps*ax[:, i]
            vp, gp = cmdv(W, fn(O, r, k, d), r); vm, gm = cmdv(W, fn(O, r, k, -d), r)
            G[:, i] = np.median(np.einsum('naj,nj->na', ax, (vp-vm)/(2*eps)), 0); Gg[i] = np.median((gp-gm)/(2*eps))
        res[k] = (G, Gg)
    return res
for name, O in [('TARGET fail steps5-40', Ofail), ('TRAIN steps5-30', Otrap)]:
    for r in (0,1):
        res = gains2(Wo, O, r, ['eef','joints','jpos_only','g2h','hpos'])
        print(f"== {name} robot{r}  (cols = δ out,lat,up; rows = v out,lat,up)")
        for k,(G,Gg) in res.items():
            print(f"  {k:9s} G=", np.round(G,3).tolist(), " dgrip", np.round(Gg,1))
# normalisation scales of relevant fields
for n in ['pot_pos','handle0_xpos','gripper0_to_handle0','robot0_eef_pos','robot0_joint_pos']:
    print(n, "std", np.round(np.sqrt(NORM['obs_var'][sl(n)]+NORM['epsilon']),3))
```