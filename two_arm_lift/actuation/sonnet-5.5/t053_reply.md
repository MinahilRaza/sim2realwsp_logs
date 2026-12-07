HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. Damping compensation inside the action clip cannot stop over‑speed where the policy saturates its commands (joint 1 at z ≈ 3 during the reach, joint 5 at about 1.4), so robot0 overshoots its handle and pushes the pot.

The per‑joint breakdown exposes a cost in G1. Its joint‑1 settings (row scale 0.5 plus a soft governor) fix the reach but make joint 1 worse than the original policy in lift (22.4 vs 19.2 mrad/s one‑step error) and hold (9.5 vs 4.5). That is because joint‑1 speed for unsaturated commands is roughly halved: 0.079 vs 0.159 rad/s at z = 1.

A sharper velocity governor is not a way out. The compensated discrete‑time loop pole is 0.444 − 0.1023·K_eff, so any governor slope above about 4 rad⁻¹·s oscillates, and above about 14 it is unstable. A velocity governor alone therefore cannot reproduce clip(z).

The policy's own computation suggests a different fix. The excess drive (z1 ≈ 3 in the reach, against about 0.4 in hold) might come from a small set of layer‑1 units that are strongly active during the reach. If so, reducing their weights onto joint 1 would moderate how hard the policy pushes in the reach while leaving lift and hold untouched. I will rank layer‑1 units by their contribution to z1 (and z5) in each phase on the recorded training states. This approach is viable if a few units carry most of the reach excess with little contribution later. If the excess is spread over many units, it is not.

```python
xR,p0R,h0R,p1R,h1R,outR = [np.asarray(z) for z in policy_forward(Worig, Otr)]
W2o_ = Worig['W2']
for j in [1,5]:
    C_ = h1R * W2o_[j][None,:]
    means = {k: C_[m].mean(0) for k, m in ph.items()}
    excess = means['reach0-25'] - 0.5*(means['lift60-120'] + means['hold150+'])
    order_ = np.argsort(-excess*np.sign(excess.sum()))
    tot = excess.sum()
    print('joint', j, 'mean z by phase', {k: round(float((h1R[m]@W2o_[j]).mean()+Worig['b2'][j]),2) for k,m in ph.items()}, 'total reach excess %.2f' % tot)
    cum = np.cumsum(excess[order_])
    print('  cumulative excess top 5/10/20/40 units:', cum[[4,9,19,39]].round(2))
    for k in order_[:10]:
        print('   unit %3d W2 %.3f | mean h1 reach %.2f grasp %.2f lift %.2f hold %.2f | contrib reach %.3f hold %.3f | std h1 hold %.2f' % (
            k, W2o_[j,k], *[h1R[m][:,k].mean() for m in ph.values()], means['reach0-25'][k], means['hold150+'][k], h1R[ph['hold150+']][:,k].std()))
```