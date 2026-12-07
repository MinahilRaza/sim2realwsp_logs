HYPOTHESIS: The target pot is ~20% larger and heavier: bar, rim and wall sit 2.8 cm higher and 1.4 cm further out relative to the robots. (1) The policy's far-approach descent is a feedforward drive tuned to 8 cm of vertical clearance, but only ~5.4 cm is available, so the fingers reach bar/rim level ~5 cm inward and wedge. Because the heavier pot yields less than in training (pot displacement 0.12 vs 0.30 cm, tilt 0.6° vs 1.5°), the wedge rarely resolves. (2) The hold set-point is proprioceptive, so the bottom is marginal.

Run 62 supports the physical part: training wedges slide free (eef 2.4 mm/step) while target wedges barely move (1.5 and 0.3 mm/step), so prevention must be the aim. A geometrically justified correction is to scale each arm's vertical approach speed by the ratio of available to expected vertical clearance (~0.5-0.55). But run 60 showed the far-approach drive is heavily saturated pre-clip, so how that scaling enters depends on which joints saturate. I will tabulate, per joint, the share at +1/−1 and the pre-activation spread during the far approach (t 0-20, recorded target and training) and during the hold. I will also show each joint's Cartesian effect (out/lat/up per unit action) at approach configurations. This tells whether a vertical-direction edit should act through de-saturating specific joints, and which joints carry the descent.

```python
def preact(W, O):
    x, pre0, h0, pre1, h1, out = policy_forward(W, O); return np.asarray(out)  # pre-clip output
for name, O in [('TRAIN far t0-20', Otr[:, 0:20].reshape(-1,119)), ('TARGET far t0-20', Otg[:, 0:20].reshape(-1,119)), ('TRAIN hold', Oh)]:
    pa = preact(Wo, O)
    print(f"== {name}")
    for r in (0,1):
        p = pa[:, 8*r:8*r+7]
        print(f"   r{r} frac>=1 {np.round((p>=1).mean(0),2)}  frac<=-1 {np.round((p<=-1).mean(0),2)}  median pre {np.round(np.median(p,0),2)}")
for r in (0,1):
    O = Otr[:, 10:25].reshape(-1,119); J = jac6(O[:, cs[r][0]], r)[:, :3]; ax = potaxes(O, r)
    Jl = np.einsum('naj,njk->nak', ax, J)*0.05*1000  # mm per unit action (commanded offset)
    print(f"robot{r} joint unit-action Cartesian effect (out,lat,up) mm commanded:")
    print("   ", [tuple(np.round(np.median(Jl[:, :, j],0),1)) for j in range(7)])
```