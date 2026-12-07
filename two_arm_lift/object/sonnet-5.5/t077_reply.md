HYPOTHESIS: The 1.2x larger target pot puts the handle bar 2.8 cm higher and 1.4 cm farther out. The policy's early feedforward descent, calibrated for the training bar height, brings the fingers to bar height while still inward, so they land on the bar or rim. Its joint-configuration height set point then keeps pressing them down there, and later holds the pot 2.8 cm too low.

Run 76 showed combining the clean shoulder/elbow perception shift with the size-gated upward drive helps only moderately in the model:
- crossing step moves from about 12-14 to 16-27;
- radial offset at crossing improves from about -6 cm to about -4 to -5 cm;
- predicted stuck rate falls from about 0.3 to about 0.2-0.23.

The drive also has two effects the no-contact model can't show. Recorded target successes include arms that were stuck for a while and later slid off and grasped (seeds 2, 21, 22, 26, 30). The drive roughly halves the downward pressing force on the bar (robot0 command -0.017 → about -0.009), which should make such recoveries more likely. It also restores the hold height.

So I'll build the gated drive as a candidate. It needs one first-layer unit that reads the pot-size cue and one last-layer unit that maps it to an upward joint command for each arm. This is the fallback "repurposed units" kind of edit, because the network has no pathway that reads pot size.

Next I'll find the two least important units: the smallest change in actions when the unit is replaced by its mean (with bias compensation) over a subsample of all recorded states.

```python
rng = np.random.default_rng(0)
Oall = np.concatenate([tr['obs'].reshape(-1,119), tg['obs'].reshape(-1,119)])
Os = Oall[rng.choice(len(Oall), 3000, replace=False)]
x, pre0, H0, pre1, H1, out = policy_forward(Wc, Os)
W1_, b1_, W2_, b2_ = Wc['W1'], Wc['b1'], Wc['W2'], Wc['b2']
act0 = np.clip(out,-1,1)
# h1 mean-ablation effect (exact): change in pre-clip output = W2[:,m]*(h1_m - mean)
eff1 = np.array([np.abs(np.outer(H1[:,m]-H1[:,m].mean(), W2_[:,m])).mean() for m in range(256)])
# h0 mean-ablation effect (exact through layer 2)
eff0 = np.zeros(256)
for k in range(256):
    dpre1 = np.outer(H0[:,k]-H0[:,k].mean(), W1_[:,k])
    h1k = np.tanh(pre1 - dpre1)
    eff0[k] = np.abs(np.clip(h1k@W2_.T + b2_, -1, 1) - act0).mean()
o1 = np.argsort(eff1)[:6]; o0 = np.argsort(eff0)[:6]
print('h1 units least effect:', [(int(m), round(float(eff1[m]),5), round(float(H1[:,m].std()),3)) for m in o1], ' median', np.median(eff1).round(4))
print('h0 units least effect:', [(int(k), round(float(eff0[k]),5), round(float(H0[:,k].std()),3)) for k in o0], ' median', np.median(eff0).round(4))
```