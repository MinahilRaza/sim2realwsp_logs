HYPOTHESIS: The target pot is about 20% larger and heavier: its centre is 1.4 cm higher (0.884 m vs 0.870 m), its handles sit 7.4 cm instead of 6.0 cm above the centre, and their horizontal radius is 16.9 cm instead of 15.5 cm. Starting lower and further inward relative to the bar, the policy's approach lands the open fingers on the rim about 5 cm inside the bar and presses down. The heavy pot does not slide, so the gripper stays parked and never grasps.

The geometry is now measured exactly. The pot centre height above the table equals the half-size (7.0 cm in training, 8.4 cm in the target). That lets the gate's "over the pot" radius follow the observed pot height: radius = (pot_z - table) + 4 cm finger half-opening + 1 cm margin, giving 13.4 cm in the target and 12 cm in training. There are no dead units, though: every hidden unit varies (sd 0.4-0.6), so any repurposed unit costs a little behaviour. I therefore need a gate that uses as few units as possible. Before building anything I'll compare idealised gate variants in the surrogate (on top of E1): the stored fixed-radius gate, the size-adaptive radius, a version without the "open" condition, and a 5-plane polygon approximation of the radius test. The polygon test is what tanh units can build exactly. If the size-adaptive polygon gate performs as well as the ideal stored gate in both environments, it is the one to build.

```python
def make_gate_gen(k2=3.0, k4=0.5, zc=0.035, ramp=0.01, rho_mode='fixed', rho=0.135, use_open=True, poly=None, margin=0.05):
    def gate(O, r):
        e = O[:, cs[r][3]]; p = O[:, 0:3]; d = (e - p)[:, :2]
        rho_ = rho if rho_mode == 'fixed' else (O[:, 2] - 0.80) + margin
        if poly is None:
            inside = np.linalg.norm(d, axis=1) < rho_
        else:
            base_ang = -np.pi/2 if r == 0 else np.pi/2
            angs = base_ang + np.deg2rad(np.array(poly))
            U = np.stack([np.cos(angs), np.sin(angs)], 1)
            inside = np.all(d @ U.T < np.broadcast_to(np.atleast_1d(rho_)[:, None] if np.ndim(rho_) else rho_, (len(O), len(angs))), axis=1)
        rel_up = -O[:, sl('gripper%d_to_handle%d'%(r,r))][:, 2]
        G = np.clip((zc - rel_up)/ramp + 0.5, 0, 1) * inside
        if use_open: G = G * (O[:, sl('robot%d_gripper_qpos'%r)][:, 0] > 0.03)
        return G
    return gate, k2, k4
P5 = [-60, -30, 0, 30, 60]
variants92 = {
  'rh fixed .135 +open': make_gate_gen(),
  'rh size-adapt +open': make_gate_gen(rho_mode='size'),
  'rh size-adapt noopen': make_gate_gen(rho_mode='size', use_open=False),
  'poly5 size-adapt +open': make_gate_gen(rho_mode='size', poly=P5),
  'poly5 size-adapt noopen': make_gate_gen(rho_mode='size', poly=P5, use_open=False),
}
for nm_, gs_ in variants92.items():
    for env_, O_ in [('TG', O0_tg), ('TR', O0_tr)]:
        TR_, AC_ = surrogate_pre(WV, O_, T=61, gate_spec=gs_)
        summarize4(env_+' '+nm_, TR_); summarize2(env_+' '+nm_, TR_, AC_)
```