HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar, about 2 cm above the handle centre, and presses down; the heavy pot does not slide, so the gripper parks. Separately, the hold height is marginal.

The grasp geometry shows my gate overlaps real grasps. The policy often holds a side bar of the 9 cm handle loop (side ≈ ±4.6 cm, out -2 to -3.5 cm), which puts the grip site at 13-14 cm from the pot centre. The "handle minus pot height" radius term also swings by ±3 cm when the pot tilts. Height does separate the two cases. Stalls sit at +2.0-2.2 cm above the handle centre (fingertips resting on the rim, which is 1 cm above the handle centre in both pots). Grasps sit at -2.4 to +1.2 cm (p5-p95) with the gripper mostly closed (only 4-13% of grasped states above 3 cm opening).

I'll redesign the gate to fire only when all three hold:
- **Rim-height band:** the grip site is 1.2-3.5 cm above the handle centre.
- **Over the rim zone:** a fixed 13 cm radius, which is the target wall at 8.4 cm plus the 4 cm finger half-opening plus margin, tested with 4 tilt-free planes.
- **Gripper open:** opening above 3.3 cm.

The check: the ideal version should be on in most stall states, almost never in grasped or held states in either environment, and should keep the surrogate approach gains.

```python
P4 = [-54, -18, 18, 54]
def make_gate_band(rho=0.13, zc=0.035, zlo=0.012, ramp_hi=0.01, ramp_lo=0.004, gth=0.033, poly=P4, k2=3.0, k4=0.5, use_open=True, use_lo=True):
    def gate(O, r):
        e = O[:, cs[r][3]]; p = O[:, 0:3]; d = (e - p)[:, :2]
        base_ang = -np.pi/2 if r == 0 else np.pi/2; angs = base_ang + np.deg2rad(np.array(poly))
        U = np.stack([np.cos(angs), np.sin(angs)], 1)
        inside = np.all(d @ U.T < rho, axis=1)
        rel_up = -O[:, sl('gripper%d_to_handle%d'%(r,r))][:, 2]
        G = np.clip((zc - rel_up)/ramp_hi + 0.5, 0, 1) * inside
        if use_lo: G = G * np.clip((rel_up - zlo)/ramp_lo + 0.5, 0, 1)
        if use_open: G = G * (O[:, sl('robot%d_gripper_qpos'%r)][:, 0] > gth)
        return G
    return gate, k2, k4
variants96 = {'band+open rho13': make_gate_band(), 'band noopen rho13': make_gate_band(use_open=False),
              'nolo +open rho13': make_gate_band(use_lo=False), 'band+open rho12': make_gate_band(rho=0.12)}
for nm_, gs_ in variants96.items():
    gfn = gs_[0]
    for envn, Oarr, D in [('TRAIN', Otr, tr), ('TARGET', Otg, tg)]:
        s_g = []
        for r in (0,1):
            G_all = np.stack([gfn(Oarr[:, t], r) for t in range(500)], 1)
            gm_ = D['phases'][:, :, 2+r].copy(); gm_[:, :60] = False
            st_ = stall_sel(Oarr, r, 60, 499); st_ = [p for p in st_ if p[2] < 0.002]
            on_st = np.mean([G_all[e, t] > 0.5 for e, t, _ in st_]) if st_ else np.nan
            s_g.append(f"r{r} on|grasped {np.mean(G_all[gm_]>0.5):.3f} on|t<60 {np.mean(G_all[:, :60]>0.5):.3f} on|stall {on_st:.2f}")
        print(f"{nm_:20s} {envn:6s} " + ' | '.join(s_g))
    for env_, O_ in [('TG', O0_tg), ('TR', O0_tr)]:
        TR_, AC_ = surrogate_pre(WV, O_, T=61, gate_spec=gs_)
        summarize4('   '+env_+' '+nm_, TR_); summarize2('   '+env_+' '+nm_, TR_, AC_)
```