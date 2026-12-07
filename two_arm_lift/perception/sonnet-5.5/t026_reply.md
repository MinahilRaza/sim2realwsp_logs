HYPOTHESIS: the target's pot-position sensor adds a constant +9.8 mm world-x bias plus σ ≈ 2.85 mm white noise to the five pot-derived position fields. The bias causes systematic hand mislocation and robot0 grasp failures, and the input-side calibration (Fix A) removes it exactly.

policy_forward returns (x, pre0, h0, pre1, h1, out). I need to know whether `out` is pre-clip, because Fix B (b2 compensation) has to be computed in pre-clip output space. I will check that, then build Fix B as b2 − mean over all training states of [out(obs + bias) − out(obs)]. This is the network's own average response to the bias, a linearised, state-independent compensation. I will evaluate it, without saving it, against Fix A and miscalibrated variants of Fix A (bias 6.9 mm and 12.7 mm, i.e. ±30%). The metrics are the systematic and RMS action deviations from the intended (recorded training) actions on synthetic target observations, and on clean training observations for the training-environment cost.

```python
out_c = o_clean[-1]
print('out is pre-clip:', np.abs(np.clip(out_c,-1,1)-A_tr_rec).max(), ' frac |out|>1:', np.mean(np.abs(out_c)>1).round(3))
out_b = policy_forward(W_orig, corrupt(Otr_flat, b_mm))[-1]
mean_shift = (out_b - out_c).mean(0)
print('mean output shift from bias', np.round(mean_shift,3))
WB = dict(W_orig); WB['b2'] = W_orig['b2'] - mean_shift
def variant_A(bx):
    s = np.zeros(119)
    for c in xcols: s[c] = bx/std[c]
    Wv = dict(W_orig); Wv['b0'] = W_orig['b0'] - W_orig['W0'] @ s; return Wv
O_syn_nonoise = corrupt(Otr_flat, b_mm)
def score(Wx):
    res={}
    for env,O in [('target_syn',O_syn),('train',Otr_flat)]:
        D = policy_act(Wx,O) - A_tr_rec
        r=[]
        for nm,m in phase_masks.items():
            r.append(np.abs(D[m].mean(0)).mean()); 
        res[env]=(np.round(r,4), round(float(np.sqrt((D**2).mean())),4))
    return res
for nm,Wx in [('orig',W_orig),('fixA 9.8mm',WA),('fixA 6.9mm',variant_A(0.0069)),('fixA 12.7mm',variant_A(0.0127)),('fixB b2-comp',WB)]:
    print(nm, score(Wx))
```