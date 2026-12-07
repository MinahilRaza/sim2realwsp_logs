HYPOTHESIS: The target gripper's finger speed is capped at ~0.021 m/s per finger, ~2.5-3x below training. The policy's "wait while the fingers are still closing" signal comes from gripper_qvel and is calibrated to fast fingers, so the slow-but-still-closing target fingers read as "settled" and the policy lifts before contact.

Run 10 quantifies the change.
- Unobstructed closing: target gap velocity sits at a hard cap of ~-0.042 m/s (p10 -0.0416), while training reaches p10 -0.105 m/s.
- Opening: median 0.038 m/s in the target vs 0.078 m/s in training.
- In seed 9 the target finger qvel samples at lift onset were only -0.005 to -0.02 m/s per finger. In run 9 that range still permitted a strong lift.

The first candidate fix rescales the gripper_qvel input pathway (W0 columns 62, 63, with a matching b0 correction for the normalisation mean) by k, roughly the speed ratio. The network would then read the target's slow fingers as moving at training speed. Before saving anything, I'll test it with counterfactual forward passes on the seed 9 target steps around the premature lift, for k = 1, 2, 2.5, 3. With the right k the lift (joint-1 action and z proxy) should be suppressed while the gap is still above the carton width. Lift should resume once the fingers are on the carton and qvel ≈ 0, which I'll check on the target steps where the carton is held.

```python
mean = NORM['obs_mean']; sd = np.sqrt(NORM['obs_var']+NORM['epsilon'])
def qvel_scaled_weights(k, W=None):
    W = dict(current_weights()) if W is None else dict(W)
    W0 = W['W0'].copy(); b0 = W['b0'].copy()
    for j in (62,63):
        # want W0[:,j]*((k*v - m)/s) = W0'[:,j]*((v-m)/s) + db  -> W0'=k*W0, db = W0[:,j]*(k-1)*m/s
        b0 += W0[:,j]*(k-1)*mean[j]/sd[j]
        W0[:,j] *= k
    W['W0']=W0; W['b0']=b0; return W
# sanity: equivalence check
Wk = qvel_scaled_weights(2.5); o = obs_t[0,:50].copy(); o2=o.copy(); o2[:,62:64]*=2.5
print('equiv check', np.abs(policy_act(Wk,o)-policy_act(W,o2)).max())
e=seeds.index(9)
for k in [1,2,2.5,3]:
    Wk=qvel_scaled_weights(k); a=policy_act(Wk, obs_t[e,60:84])
    print('k',k,' a1:', np.round(a[::2,1],1), ' z mm:', np.round(zcmd(a[::2])*1000,1), ' a7:', np.round(a[::2,7],1))
print('gap', np.round(obs_t[e,60:84:2,60]-obs_t[e,60:84:2,61],3))
```