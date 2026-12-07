HYPOTHESIS: The 1.2x larger target pot raises the handle bar by 2.8 cm. The policy's feedforward early descent brings the fingers within 3 cm of the bar around step 11 in the target (step 22 in training), while the gripper is still 5-6.5 cm radially inward instead of about 3 cm, so they land on the bar or rim. Its configuration-based hold set point is also 2.8 cm too low for the larger pot.

Run 67 (before the harmless printing error) gave a clean picture. In both environments, whether an arm gets stuck depends mainly on its radial offset when it first comes within 3 cm above the bar. Stuck arms are more inward: target -6.5 vs -5.3 cm, training -3.8 vs -2.7 cm. Vertical speed, radial speed and finger angle do not differ.

The target arm arrives about 11 steps earlier and 3 cm more inward. So the fix must slow the early descent enough that this moment happens roughly 10 steps later.

A size-gated upward drive does that. Calibrating its strength from the measured hold stiffness, so that the held handle height rises by exactly the extra 2.8 cm, gives about 0.42 (robot0) and 0.60 (robot1). That matches the range where the approach model looks training-like.

Next I'll fit a pooled stuck-probability curve on that radial offset and check its calibration on the model's original-policy paths in both environments. If it reproduces roughly 5-10% stuck in training and 35-60% in target, I can use it to score candidate fixes.

```python
y = F.stuck.values.astype(int)
lr = LogisticRegression(C=10.0).fit(F[['rad']].values, y)
print('logit P(stuck|rad): coef %.1f intercept %.2f' % (lr.coef_[0,0], lr.intercept_[0]), '| acc', round(lr.score(F[['rad']].values,y),3))
for rv in [-0.08,-0.06,-0.05,-0.04,-0.03,-0.02,-0.01]:
    print(f'  rad {rv:+.2f}: P(stuck) {lr.predict_proba([[rv]])[0,1]:.2f}')
def pred_stuck(P):
    out={}
    for r in (0,1):
        ps=[]; rads=[]; ts=[]
        for p in P[r]:
            idx = np.where(p[:,2]<0.03)[0]
            if len(idx)==0: ps.append(0.0); continue        # never comes within 3cm (hover) -> not stuck, counted separately
            t=idx[0]; rad=p[t,1]; rads.append(rad); ts.append(t); ps.append(lr.predict_proba([[rad]])[0,1])
        out[r]=(np.mean(ps), np.mean(rads) if rads else np.nan, np.mean(ts) if ts else np.nan)
    return out
for nm,D in [('TRAIN',tr),('TARGET',tg)]:
    _,P = eval_model(Wc, D, range(20) if D is tg else range(40), T=61)
    o = pred_stuck(P)
    print(nm,'orig model: ' + ' | '.join(f'r{r}: P(stuck) {o[r][0]:.2f} rad@cross {o[r][1]:+.3f} t@cross {o[r][2]:.1f}' for r in (0,1)))
```