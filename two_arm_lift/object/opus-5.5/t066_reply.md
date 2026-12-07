HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). (1) The policy's approach descends at near-maximal speed until its proprioceptively-gated threshold ~1.5-3 cm above where it expects the bar, while its outward reach proceeds at a fixed ~2 mm/step. With only ~5.4 cm clearance and ~1.4 cm extra reach, it arrives at rim level 3-5 cm too far inward and wedges. (2) The hold set-point is proprioceptive, so the bottom is marginal.

Run 65 shows that rescaling the shoulder (joint 2) rows alone does little until s = 0.2. Even then robot0's crossing moves only to −3.6 cm (−3.0 with translation; ok-share 0.39-0.43) and robot1 stays at −5.0, while training degrades. The crossing step for robot0 is unchanged at s=0.33, so other joints must carry much of the early descent, or compensate in closed loop. Before choosing any output-side edit, I need the actual per-joint Cartesian contributions to the far-approach motion. I will decompose, in the surrogate (t 0-15, target starts), the commanded and realized (out, up) motion into per-joint parts for the original policy and for s=0.2. This reveals which joints produce descent and outward reach, and whether the network compensates through other joints when the shoulder is weakened.

```python
def joint_contrib(W, O0, T=16, perceive=None):
    TR, AC = surrogate_t(W, O0, T=T, perceive=perceive)
    out = {}
    for r in (0,1):
        Cs = []
        for t in range(T):
            O = TR[:, t]; J = jac6(O[:, cs[r][0]], r)[:, :3]; ax = potaxes(O, r)
            Jl = np.einsum('naj,njk->nak', ax, J)*0.05*1000        # (n,3,7) mm per unit action
            Cs.append(Jl * AC[:, t, None, 8*r:8*r+7])               # per-joint commanded (out,lat,up)
        Cs = np.stack(Cs, 1)  # (n,T,3,7)
        out[r] = Cs.mean((0,1))
        R0 = potframe(TR[:, 0], r); R1 = potframe(TR[:, T-1], r)
        out[(r,'real')] = np.median((R1 - R0)*1000/(T-1), 0)
    return out
for nm, W in [('orig', Wo), ('s0.2', W_scale_rows(Wo, [1,9], 0.2))]:
    jc = joint_contrib(W, O0_tg)
    for r in (0,1):
        print(f"{nm} r{r}: mean commanded mm/step per joint, out row: {np.round(jc[r][0],1)}  up row: {np.round(jc[r][2],1)} | sums out {jc[r][0].sum():.1f} up {jc[r][2].sum():.1f} | realized (out,lat,up) mm/step {np.round(jc[(r,'real')],2)}")
```