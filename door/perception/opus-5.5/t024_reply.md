HYPOTHESIS: The constant +1 cm world-x offset of the target's handle_pos sensor is the main cause of failure: it shifts the gripper's x clearance at the handle down by about 1.1 cm into the collision zone. Fix A removes it exactly. Separately, the clean policy's own clearance is marginal (its low tail causes all 6 training failures).

All 6 training failures have low clearance (x_cross 0.007–0.019): two stalls with the gripper never opening, four partial turns after a poor grasp. Every one of the 74 training episodes with x_cross > 0.019 succeeded, including the 40 between 0.025 and 0.037 (the maximum observed). So after Fix A the target should match training (≈94%), and the remaining risk is the policy's own low-clearance tail, which correlates with door placement (corr with door_x −0.42), not with the target change. One option is a small extra calibration margin m (reading the handle m mm further −x than the bias alone implies), giving more clearance in both directions of error. To judge whether that is worth it or just tuning, I'll fit a simple data model P(success | clearance) on all 120 episodes with true clearance known. I'll then predict target success for Fix A (m=0) and for m = 2–5 mm, and check where the shifted clearance distribution leaves the observed safe range (max 0.037). If the predicted gain is within the ±2–3 pp uncertainty of a 200-episode score, I'll keep pure Fix A as the cause-based fix rather than add a tuned set point.

```python
from sklearn.linear_model import LogisticRegression
Rall=R.dropna(subset=['x_cross']).copy()
X=Rall[['x_cross']].values*100; y=Rall.succ.values
lr=LogisticRegression(C=10.0).fit(X,y)
print('logistic: P=0.5 at x_cross=%.4f, slope per cm %.2f'%(-lr.intercept_[0]/lr.coef_[0,0]/100, lr.coef_[0,0]))
xtr=trR.x_cross.dropna().values
for m in [0,0.002,0.003,0.004,0.005]:
    p=lr.predict_proba((xtr+m)[:,None]*100)[:,1].mean()
    print(f'm={m*1000:.0f}mm: predicted success (clearance model) {p:.3f}; shifted clearance 5/50/95%: {np.quantile(xtr+m,[.05,.5,.95]).round(3)}; frac above observed max 0.037: {(xtr+m>0.037).mean():.2f}')
# non-parametric: empirical success of train eps with x>=thr
for thr in [0.012,0.015,0.017,0.019]:
    m_=trR.x_cross<thr; print('train eps x_cross<%.3f: n=%d, success %.2f'%(thr,m_.sum(),trR.succ[m_].mean()))
```