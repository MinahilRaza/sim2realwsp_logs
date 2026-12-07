HYPOTHESIS: The target's handle_pos sensor reads the true position plus a constant world-frame bias of +0.0098 m in x plus 2.8 mm white noise, and the bias is the main cause of the failures.

The handle-to-door offset is not rigid in training. Its z component changes by up to 15 cm across phases (std 3.4 cm at hinge≈0, and it depends on the handle turn angle). So a clean door-derived replacement of the handle sensor can't be a simple constant offset, and I need to test it quantitatively as the second, fundamentally different fix. The per-axis noise sensitivity after edit B is small: it is only x-noise on joint 3 and the gripper, at about 0.04 rms.

This block does four things:
- (a) A tighter bias estimate from the late static phase, when the door is open and static, to confirm the bias is constant and not state-dependent.
- (b) A matched-step check that the early-phase dynamics are equal in the two environments.
- (c) Alternative Fix 2: rewire the handle inputs to door signals using a linear model in hinge_qpos and handle_qpos, evaluated offline without saving.
- (d) Alternative Fix 3: an output-side b2 shift that cancels the mean action error.

```python
# (a) late static phase bias: both envs, last 60 steps, episodes successful in both; compare handle_q and hinge too
rows=[]
for e in range(20):
    if tr['success'][e] and tg['success'][e]:
        sl_ = slice(440,500)
        rows.append((v_tg[e,sl_].mean(0)-v_tr[e,sl_].mean(0), f(O_tg,'handle_qpos')[e,sl_,0].mean()-f(O_tr,'handle_qpos')[e,sl_,0].mean(), hing_tg[e,sl_].mean()-hing_tr[e,sl_].mean()))
D = np.array([r[0] for r in rows]); print('late-phase diff (handle-door) n=%d mean'%len(D), D.mean(0).round(4), 'SE', (D.std(0)/np.sqrt(len(D))).round(4))
print('  handle_q diff', np.mean([r[1] for r in rows]).round(4), 'hinge diff', np.mean([r[2] for r in rows]).round(4))
# (b) early dynamics, t<30 only (states matched until behaviours diverge)
def dyn_slope_t(O,A,T):
    q=O[...,q_idx][:,:T+1]; dq=q[:,1:]-q[:,:-1]; a=A[:,:T,:7]
    return np.array([np.sum(dq[...,j]*a[...,j])/np.sum(a[...,j]**2) for j in range(7)])
print('early slope train', dyn_slope_t(O_tr,A_tr,30).round(4)); print('early slope target', dyn_slope_t(O_tg,A_tg,30).round(4))
# (c) Fix 2: linear door-based handle model
Otr_full = tr['obs'].reshape(-1,64)
v_full = Otr_full[:,idx_hp]-Otr_full[:,0:3]
Xf = np.c_[np.ones(len(Otr_full)), Otr_full[:,6], Otr_full[:,13]]
coef, *_ = np.linalg.lstsq(Xf, v_full, rcond=None)     # data model of handle-door offset
res = v_full - Xf@coef
print('door-based model coef [c,g_hinge,k_hq] per axis:\n', coef.round(4)); print('residual std (m) per axis', res.std(0).round(4), ' (noise std was 0.0028)')
def make_fix2(W):
    W2 = {k:v.copy() for k,v in W.items()}
    for (hcols, dcols) in ((idx_hp, np.arange(0,3)), (idx_h2e, np.arange(7,10))):
        for a in range(3):
            h, d = hcols[a], dcols[a]; w = W['W0'][:,h]
            W2['W0'][:,d] += w * s_[d]/s_[h]
            W2['W0'][:,6]  += w * coef[1,a]*s_[6]/s_[h]
            W2['W0'][:,13] += w * coef[2,a]*s_[13]/s_[h]
            c_eff = coef[0,a] - mean_[h] + mean_[d] + coef[1,a]*mean_[6] + coef[2,a]*mean_[13]
            W2['b0'] += w*c_eff/s_[h]
            W2['W0'][:,h] = 0.0
    return W2
W_F2 = make_fix2(W_orig)
# sanity: Fix2 on perfectly-modelled obs should reproduce original approx; evaluate on corrupted train all-phase and target pre-contact
print('FIX2 pre-contact err vs intended', rms(policy_act(W_F2,Ot)-a_o))
print('FIX2 all-phase corrupted train err', rms(policy_act(W_F2,Ocor)-a_int), ' (clean-train err equal since sensor ignored)')
# (d) Fix 3: output-side constant shift
W_F3 = {k:v.copy() for k,v in W_orig.items()}; W_F3['b2'] = W_F3['b2'] - (a_noisy-a_o).mean(0)
print('FIX3 (b2 shift) pre-contact err', rms(policy_act(W_F3,Ot)-a_o), ' all-phase corrupted train err', rms(policy_act(W_F3,Ocor)-a_int))
print('EDIT B for reference: pre-contact', rms(policy_act(W_B,Ot)-a_o), ' all-phase', rms(policy_act(W_B,Ocor)-a_int))
```