HYPOTHESIS: The constant +1 cm world-x offset of the target's handle_pos sensor is the cause of the extra failures: it shifts the gripper's x clearance at the handle down by about 1.1 cm into the collision/stall zone. Fix A (layer-0 re-calibration of the handle-x input direction) removes it exactly.

Localisation shows the handle-x reading is spread across the hidden layer. Correcting only the top 5, 20 or 80 most influential units removes 8–17%, 34–50% or 73–79% of the systematic action error respectively, and only the full column-direction correction removes about 99%. So the right place to fix it is the input direction (the x columns of handle_pos and handle_to_eef), not individual units, which is what Fix A does. Fix B's weight-form implementation matches its observation-transform version (diff 1.5e-6), so its scores are scores of real tensors. Finally I'll predict success for each candidate in each environment with one model. A sensor-reading error e shifts true clearance by −e (the policy drives the observed error to its set point), so predicted success is the mean of P(success | x_cross − e) over the 100 training clearances, with e set by each fix. First I'll validate this model on the one case with known outcome: the original policy in the target (e = +1 cm) should predict about 70%, against 14/20 observed. Then I'll report Fix A and Fix B in both environments.

```python
xtr_all = trR.x_cross.values; okm=~np.isnan(xtr_all)
# per-episode approach-phase residual of door-based estimate (Fix B reading error), x component
R3=resid.reshape(100,500,3); phm=php.reshape(100,500)
eB=np.array([R3[e][phm[e]=='approach',0].mean() for e in range(100)])
def pred(err):  # err: reading error in x (scalar or per-episode array)
    xs=(xtr_all-err)[okm]; return lr.predict_proba(xs[:,None]*100)[:,1].mean(), np.quantile(xs,[.05,.5,.95]).round(3), (xs>0.037).mean()
cases={'orig  @target (e=+1cm)  [observed 14/20=0.70]':0.010,'orig  @train  (e=0)     [observed 0.94]':0.0,
       'FixA  @target (e=0+noise)':0.0,'FixA  @train  (e=-1cm)':-0.010,'FixB  @both   (e=rot. residual)':eB}
for k,v in cases.items():
    p,q,f=pred(v); print(f'{k:45s} predicted success {p:.2f}  clearance 5/50/95% {q}  frac beyond observed max {f:.2f}')
print('Fix B per-episode x reading error (mm): mean %.1f std %.1f min %.1f max %.1f'%(eB.mean()*1e3,eB.std()*1e3,eB.min()*1e3,eB.max()*1e3))
```