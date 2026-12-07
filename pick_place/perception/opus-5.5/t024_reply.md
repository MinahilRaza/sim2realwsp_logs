HYPOTHESIS: The only change in the target environment is a corrupted carton-position sensor: a constant world-frame bias b = (0.015, 0.015, 0) m plus about 3 mm white noise on milk_pos, propagated into milk_to_eef_pos. Arm, controller and gripper dynamics are unchanged. The policy follows the perceived carton position, so it misplaces the hand and fails or delays the grasp. Fix B (saved) cancels the bias inside the first layer.

In free motion (steps 1–30), the one-step dynamics model fitted on training data predicts target transitions as accurately as held-out training transitions. Joint residuals are about 0 in both, and finger residual std is 0.0004 in both. The larger residuals seen earlier occur only when the hand is within 6 cm of the carton, i.e. contact, so the dynamics are unchanged. Next I want to localise the harm at the unit level. For each first-layer unit, I will measure how much its activation changes when bias is added to training observations. I will then rank units by that change times their downstream influence on the actions, measured with the second layer and W2. Causal test: apply the bias correction (Fix B) to only the top-k units and see how much of the action recovery that gives. If a few dozen units carry most of the harm, the problem is a localised carton-relative-position channel. If recovery needs all units, the bias acts as a distributed input shift, and the input-pathway correction is the natural level for the fix.

```python
xc, pre0c, h0c, pre1c, h1c, outc = [np.asarray(v) for v in policy_forward(Wbase, Otr.reshape(-1,64))]
xb, pre0b, h0b, _, _, _ = [np.asarray(v) for v in policy_forward(Wbase, Otr_bias.reshape(-1,64))]
m_pre = pre.reshape(-1) | hold.reshape(-1)
dh0 = (h0b-h0c)[m_pre]
# downstream sensitivity: approx linearized effect of h0 change on output: W2 diag(1-h1^2) W1
W1o = load_original('W1'); W2o = load_original('W2')
sub = np.where(m_pre)[0][::20]
eff = np.zeros(256)
for i in sub:
    Jh = W2o @ (((1-h1c[i]**2)[:,None]) * W1o)   # 8x256
    eff += np.abs(Jh * (h0b[i]-h0c[i])[None,:]).sum(0)
eff /= len(sub)
order = np.argsort(-eff)
print('top 20 units by bias-induced action effect:', order[:20])
print('their effect', eff[order[:20]].round(4)); print('cumulative share top 10/20/40/80:', [round(eff[order[:k]].sum()/eff.sum(),3) for k in (10,20,40,80)])
# m2e weight norms of top units vs typical
cn = np.linalg.norm(W0o[:,0:3]/sd_o[0:3],axis=1)
print('m2e column norm (per m) top units', cn[order[:10]].round(1), 'median all', np.median(cn).round(1))
# causal: apply Fix B only to top-k units
for k in [10,20,40,80,256]:
    W0k = W0o.copy(); b0k = b0o.copy(); idx = order[:k]
    W0k[idx] = W0B[idx]; b0k[idx] = b0B[idx]
    Wk = Wwith(W0k,b0k)
    print(f'Fix B on top {k:3d} units: window dev', np.round(windev(act(Wk,Otr_bias)),4), ' pre', phase_dev(act(Wk,Otr_bias),A_clean)[:40])
```