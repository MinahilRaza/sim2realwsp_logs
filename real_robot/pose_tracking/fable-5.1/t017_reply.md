HYPOTHESIS: the policy drives a 4.6 Hz limit cycle on the real robot; body wobble is coherent with the arm but contributes only ~0.06 m/s to tip_vel (not the main driver), so I now suspect the real arm's response to the reference (its tracking dynamics from reference to joint position) differs from the simulated PD tracking in a way that destabilizes the policy's velocity feedback

Body coupling is real but weak (ang_vel 4.6 Hz peak, coherence 0.4, but body contribution to tip_vel is only 0.06 m/s vs 0.3 m/s from joints, and training observation noise had the same magnitude). To isolate the plant difference, I identify a linear FIR model from reference position to measured joint position for each joint in both environments (least squares on the data — a model of the data, not of the weights), aligning conventions (target arm_q is read at the step start, training arm_q at the step end), and compare impulse responses: dead time, rise time, overshoot and DC gain. Confirmation: the real arm shows extra dead time or an under-damped/overshooting response relative to the sim; refutation: nearly identical responses, in which case the destabilizer must be in the observation/feedback itself.

```python
def fit_fir(ref_list, q_list, ntap=16):
    X=[]; Y=[]
    for ref, q in zip(ref_list, q_list):
        T = len(ref)
        for t in range(ntap, T):
            X.append(np.concatenate([ref[t-ntap+1:t+1][::-1], [1.0]]))  # ref[t], ref[t-1], ...
            Y.append(q[t])
    X=np.array(X); Y=np.array(Y)
    h, *_ = np.linalg.lstsq(X, Y, rcond=None)
    pred = X@h; r2 = 1-np.var(Y-pred)/np.var(Y)
    return h[:-1], r2
ntap=16
print("FIR impulse response (step response cumulative) of q vs ref, taps 0..15 (0.02 s each)")
print("TARGET (q shifted: q[t+1] vs ref[t], motion segments of all rollouts)")
hT = {}
for j in range(6):
    refs=[]; qs=[]
    for e in range(20):
        L = tg['length'][e]; d = logs[e]
        ref = d[f'arm_ref_q[{j}]'][:L-1]; q = d[f'arm_q[{j}]'][1:L]
        refs.append(ref); qs.append(q)
    h, r2 = fit_fir(refs, qs, ntap); hT[j]=h
    print(f"{J[j]} r2={r2:.4f} dc={h.sum():.3f} step-resp:", np.round(np.cumsum(h),2))
print("TRAINING (reference_q[t] vs arm_q[t], rollouts 0-99)")
hR = {}
for j in range(6):
    refs=[]; qs=[]
    for e in range(100):
        L = tr['length'][e]
        refs.append(tr['reference_q'][e,:L,j]); qs.append(tr['arm_q'][e,:L,j])
    h, r2 = fit_fir(refs, qs, ntap); hR[j]=h
    print(f"{J[j]} r2={r2:.4f} dc={h.sum():.3f} step-resp:", np.round(np.cumsum(h),2))
np.savez('/work/fir_models.npz', hT=np.array([hT[j] for j in range(6)]), hR=np.array([hR[j] for j in range(6)]))
```