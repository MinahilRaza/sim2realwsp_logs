HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.6 vs ≈1.1, kp unchanged; robot1 unchanged); due to per-step target re-anchoring the arm responds ~1.7–1.8× more strongly per unit command, so under the policy's largely saturated approach commands robot0 runs too fast, overshoots and knocks/tilts the pot.

Saturation limits the damping edit: in fast approach states only ~60% (target) / 36% (train) of the nominal velocity feedback survives the ±1 clip, because the policy's pre-clip outputs are often 1.6–3. The other lever for the saturated regime is to make robot0 act less strongly (scale W2 rows 0–6 and b2[0:7] by s<1), which both reduces saturation (making the damping effective) and compensates the 1.7× plant gain; but a weaker output could hurt the hold phase if sustained near-saturated commands are needed to carry the pot. I therefore check the hold-phase action statistics in the training rollouts (per-joint mean/quantiles of robot0's pre-clip and clipped actions after success) and how often holding relies on saturated outputs; if sustained commands stay well below 1, row scaling by ~0.6–0.7 is safe to combine with the damping.

```python
O = tr['obs'].reshape(-1,119); X = normalize(O); P = np.concatenate([phase_of(tr['phases'][i]) for i in range(100)])
pre = preclip_from_x(W, X); act = np.clip(pre,-1,1)
for p,pn_ in enumerate(['approach','grasping','lifting','holding']):
    sel=P==p
    print(f"{pn_:9s} robot0 joints: mean a {act[sel,:7].mean(0).round(2)} | mean pre {pre[sel,:7].mean(0).round(2)} | frac |pre|>1.67 {(np.abs(pre[sel,:7])>1.67).mean(0).round(2)}")
    print(f"          robot1 joints: mean a {act[sel,8:15].mean(0).round(2)} | frac |pre|>1.67 {(np.abs(pre[sel,8:15])>1.67).mean(0).round(2)}")
# per-episode mean action during holding for robot0 joints (sustained bias needed to hold?)
hold_means = []
for i in range(100):
    ph = tr['phases'][i]; s = ph[:,5]
    if s.sum()>50: hold_means.append(np.clip(preclip_from_x(W, normalize(tr['obs'][i][s])),-1,1)[:,:7].mean(0))
hold_means=np.array(hold_means); print("per-episode mean robot0 joint action while holding: mean", hold_means.mean(0).round(2), " min", hold_means.min(0).round(2), " max", hold_means.max(0).round(2))
# how does the pre-clip scale under s=0.6: frac saturated in approach
for s in [1.0,0.8,0.7,0.6,0.5]:
    sel=P==0; print(f"s={s}: approach frac |s*pre|>1 robot0 joints {(np.abs(s*pre[sel,:7])>1).mean():.2f}; holding mean |a| robot0 {np.abs(np.clip(s*pre[P==3,:7],-1,1)).mean():.3f} (orig {np.abs(act[P==3,:7]).mean():.3f})")
```