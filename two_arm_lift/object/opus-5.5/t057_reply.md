HYPOTHESIS: The target pot is ~20% larger, so the bar, rim and wall are 2.8 cm higher and 1.4 cm further out relative to the robots. The policy's approach descends feedforward while far from the handle and regulates height relative to the bar only near it. In the target it therefore reaches bar/rim level while still ~5 cm inward, the outer finger lands on top of the bar and the inner finger on the rim, and it never closes.

Run 56 shows the crude "stall" criterion is noisy: training stalls too, 14% when crossing out ≥ −2 cm and ~40% below −2. Still, target crossings are far more inward (r0: 15/20 below −4 cm, none ≥ −2), consistent with fingertips needing out ≳ −2 cm (outer finger past the bar) before dropping below ~2.5 cm. Run 54's free-space surrogate showed the target descent still stops near the correct height relative to the bar, so some vertical regulation must exist close to the handle, even though the far-approach gain is ≈0. I will measure the local gain of the vertical command with respect to the handle's relative height (g2h_z) and the robot's own height, binned by horizontal distance to the handle, over training approach steps 0-60. If the vertical feedback is strong near the handle and vanishes when far, the edit should extend that existing regulation to the far approach rather than add new behaviour.

```python
def vgain_vs_dist(W, O, r, eps=0.01):
    ax = potaxes(O, r); d = eps*ax[:, 2]
    vp, gp = cmdv(W, pert2(O, r, 'g2h', d), r); vm, gm = cmdv(W, pert2(O, r, 'g2h', -d), r)
    g_g2h = np.einsum('naj,nj->na', ax, (vp-vm)/(2*eps))[:, 2]; gg = (gp-gm)/(2*eps)
    vp, _ = cmdv(W, pert(O, r, 'robot', d), r); vm, _ = cmdv(W, pert(O, r, 'robot', -d), r)
    g_rob = np.einsum('naj,nj->na', ax, (vp-vm)/(2*eps))[:, 2]
    v0, g0 = cmdv(W, O, r)
    return g_g2h, g_rob, gg, np.einsum('naj,nj->na', ax, v0)
Oa = Otr[:, 0:60].reshape(-1,119); sub = rng.choice(len(Oa), 2500, replace=False); Oa = Oa[sub]
for r in (0,1):
    R = potframe(Oa, r); dh = np.linalg.norm(R[:, :2], axis=1); up = R[:, 2]
    gz, gr, gg, v0 = vgain_vs_dist(Wo, Oa, r)
    bins = [0, 0.015, 0.025, 0.035, 0.05, 0.07, 0.2]; b = np.digitize(dh, bins)
    print(f"robot{r}: horizontal dist bin | n | dv_up/d g2h_z | dv_up/d robot_up | dgrip/d g2h_z | mean rel_up cm | mean v_up mm/step")
    for i in range(1, len(bins)):
        m = b == i
        if m.sum() < 10: continue
        print(f"   [{bins[i-1]*100:.1f},{bins[i]*100:.1f}) cm  n={m.sum():4d}  {np.median(gz[m]):6.3f}  {np.median(gr[m]):6.3f}  {np.median(gg[m]):6.1f}  {up[m].mean()*100:5.1f}  {v0[m,2].mean()*1000:6.2f}")
    # also binned by rel_up for near cases
    m = dh < 0.03; b2 = np.digitize(up, [-0.1, -0.01, 0.0, 0.01, 0.02, 0.04, 0.2])
    print("   near (<3cm horiz) by rel_up bin: ", [(i, int((b2[m]==i).sum()), round(np.median(gz[m][b2[m]==i]),3) if (b2[m]==i).sum()>5 else None, round(v0[m][b2[m]==i,2].mean()*1000,2) if (b2[m]==i).sum()>5 else None) for i in range(1,7)])
```