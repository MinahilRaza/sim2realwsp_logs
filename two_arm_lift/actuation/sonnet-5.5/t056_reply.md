HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. This nearly doubles the low‑frequency gain from action to joint speed (0.285 vs 0.154 rad/s per unit action). Saturated reach commands overshoot, and in the hold the policy's slow height‑ and posture‑regulation loop on joint 1 becomes oscillatory, so the pot drops.

The spectra separate two hold behaviours:
- **Training chatter:** the "oscillating" hold in training is a small 6.9 Hz chatter on joints 0, 2 and 5. It is the same in the target (power 30 vs 32).
- **Target joint‑1 wander:** the target adds a large slow oscillation at 0.29 Hz on joint 1 (power 86 vs 6) and on joint 3 (13 vs 3.6). Failed holds (episodes 0, 8, 18) show lag‑1 velocity autocorrelations of 0.9 and above on every joint, i.e. slow wandering, not chatter.

This fits a doubled outer‑loop gain. Linear damping compensation restores the low‑frequency gain, and for joint 1 that is exactly the case G1 compromises. In G1, joint 1's linear‑regime gain is 0.5× training (the hold loop is stable but sluggish), while uncompensated it is 1.85× (oscillating). The joint‑1 conflict is that z1 ≈ 3 in the reach needs strong limiting, while |z1| ≈ 0.35 in the hold needs a gain of 0.851. A velocity‑only governor cannot separate the two, and discrete‑time stability caps its slope at about 12. The network may already separate them internally: the stored reach direction in layer‑1 space (dvec, with phi = projection) could provide a reach indicator. I will check how cleanly phi separates the reach from later phases in training and target data. A clean separation (std in hold well below 0.2) would allow a joint‑1 drive reduction that acts only in the reach.

```python
print('dvec', np.shape(dvec), 'm_rest', np.shape(m_rest), 'm_reach', np.shape(m_reach), '|dvec| %.2f' % np.linalg.norm(dvec))
print('dvec==m_reach-m_rest:', np.allclose(dvec, m_reach - m_rest))
phiR = phi(h1R)
for k_, m in ph.items():
    print('%-11s phi mean %.2f std %.2f 5-95pct %s' % (k_, phiR[m].mean(), phiR[m].std(), np.percentile(phiR[m], [5, 95]).round(2)))
# per-step profile around reach end
print('phi by step (mean over eps):', np.array([phiR[tt==t].mean() for t in [0,5,10,15,20,25,30,35,40,50,60,80]]).round(2))
z1R = (h1R@Worig['W2'][1] + Worig['b2'][1])
print('corr(phi, z1) all %.2f ; corr in reach %.2f' % (np.corrcoef(phiR, z1R)[0,1], np.corrcoef(phiR[ph['reach0-25']], z1R[ph['reach0-25']])[0,1]))
Otg_ = tg['obs'].reshape(-1,119).astype(np.float64); h1G = np.asarray(policy_forward(Worig, Otg_)[4]); phiG = phi(h1G); ttg = np.tile(np.arange(500), 20)
for name_, m in [('reach', ttg<25), ('grasp', (ttg>=25)&(ttg<60)), ('lift', (ttg>=60)&(ttg<120)), ('hold', ttg>=150)]:
    print('target %-6s phi mean %.2f std %.2f 95pct %.2f' % (name_, phiG[m].mean(), phiG[m].std(), np.percentile(phiG[m], 95)))
```