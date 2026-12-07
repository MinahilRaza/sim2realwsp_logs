HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b = (0.015, 0.015, 0) m plus about 3 mm white noise. The policy is hurt mainly through milk_to_eef_pos, which carries R(q)^T·b. Cancelling that term inside the first layer should restore the intended actions.

On all training states, the first-order Taylor expansion of R(q)^T·b in eef_quat (Fix B) reproduces the true gripper-frame error with RMS 1–1.5 mm (max 8 mm). The constant correction (Fix A) leaves up to 9 mm RMS in x, and no correction leaves 10–18 mm. Now I will write both corrections into W0/b0 as actual weight arrays, without saving yet. The milk_pos columns get b0 −= W0[:, milk]·(b/σ) in both. The m2e columns get a constant offset (A), or a constant plus a term in the normalised eef_quat inputs (B). For each, I will measure the action error against clean actions on bias+noise-corrupted training observations (the stand-in for the target), split by phase. I will also measure the action change on clean training observations (the cost in the training environment). Fix B should bring the bias-induced pre-grasp error (0.095 arm / 0.070 grip) down to about the noise-only floor (0.017 / 0.020). Fix A should do clearly worse. I will also check that no edited input is clipped by the normalisation, since clipping would make the linear correction inexact.

```python
mean_o = NORM['obs_mean']; sd_o = np.sqrt(NORM['obs_var']+NORM['epsilon'])
W0o = load_original('W0').astype(np.float64); b0o = load_original('b0').astype(np.float64)
def make_edit(kind, b=b_true, q_ref=q0):
    W0n = W0o.copy(); b0n = b0o.copy()
    # milk_pos pathway: exact constant correction
    b0n -= W0o[:,7:10] @ (b/sd_o[7:10])
    C = W0o[:,0:3] / sd_o[0:3][None,:]   # pre0 per metre of m2e
    fr = f_q(q_ref, b); Jr = jac_f(q_ref, b)
    if kind=='A':
        b0n -= C @ fr
    elif kind=='B':
        mq = mean_o[52:56]; sq = sd_o[52:56]
        b0n -= C @ (fr + Jr @ (mq - q_ref))
        W0n[:,52:56] -= (C @ Jr) * sq[None,:]
    return W0n, b0n
Wbase = {k: load_original(k) for k in NAMES}
def Wwith(W0n,b0n):
    d = dict(Wbase); d['W0']=W0n.astype(np.float32); d['b0']=b0n.astype(np.float32); return d
# clipping check on relevant columns
xn = (np.concatenate([Otr.reshape(-1,64), tgo.reshape(-1,64)]) - mean_o)/sd_o
for nm_,sl in [('m2e',slice(0,3)),('milk',slice(7,10)),('quat',slice(52,56))]:
    print(nm_, 'max |x|', np.abs(xn[:,sl]).max().round(2))
rng = np.random.default_rng(1)
Otr_bias = corrupt(Otr)
Otr_bn = corrupt(Otr, noise=0.0031, rng=np.random.default_rng(1))
def phase_dev(A, Aref):
    d=np.abs(A-Aref)
    return f'pre arm {d[pre][:,:7].mean():.3f} grip {d[pre][:,7].mean():.3f} | hold arm {d[hold][:,:7].mean():.3f} grip {d[hold][:,7].mean():.3f} | post arm {d[post][:,:7].mean():.3f} grip {d[post][:,7].mean():.3f}'
results={}
for kind in ['none','A','B']:
    Wk = Wbase if kind=='none' else Wwith(*make_edit(kind))
    results[kind]=Wk
    print(kind, 'BIAS     :', phase_dev(act(Wk,Otr_bias), A_clean))
    print(kind, 'BIAS+NOISE:', phase_dev(act(Wk,Otr_bn), A_clean))
    print(kind, 'CLEAN(train env):', phase_dev(act(Wk,Otr), A_clean))
```