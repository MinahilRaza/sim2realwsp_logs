HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay), so the approach/descent runs at ~0.72× speed; the policy's velocity-timed gripper chatter then pre-closes the fingers too early and too far, so they close fully several cm above the grasp height and topple or miss the carton.

The scale scan shows a clean dose–response: the close duty cycle on clean target descent states falls from 0.52 (orig; training reference 0.44) to 0.23 at s = 1.39, 0.16 at 1.6 and 0.11 at 2.0, while the costs grow with s — training commit delays (p90 +7 → +9 steps), release delays (max +4 → +11 steps at s = 2), post-release flips (0.4% → 1.0%) and joint-action changes (mean |Δa| 0.18 → 0.38). At s = 1.39 the target duty already sits below the training reference, which should more than compensate for the ~1.4× longer descent, so I keep 1.389 (the physically measured ratio) rather than over-correcting. The remaining question is what the joint-action changes (mean |Δa| 0.18) do: I will break them down by phase and test whether they act like extra braking (Δa opposing the joint velocity), which would be benign/helpful in a delayed low-gain system, or like random noise/saturation changes, which would argue for restricting the edit to the gripper pathway.

```python
A_tr_e = a_tr_e; A_tg_e = a_tg_e
def phase_label(D):
    ph = D['phases']; lab = np.full(ph.shape[:2], 0)  # 0 approach, 1 grasp/lift, 2 carry, 3 place/backoff
    lab[ph[:,:,1]|ph[:,:,2]] = 1; lab[ph[:,:,3]] = 2; lab[ph[:,:,4]|ph[:,:,5]] = 3
    return lab
lab_tr = phase_label(tr); lab_tg = phase_label(tg)
names = ['approach','grasp/lift','carry','place/backoff']
vn_tr = (tr['obs'][:,:,35:42]-mu[35:42])/sd[35:42]
for k,nm in enumerate(names):
    m = lab_tr==k
    da = (A_tr_e[:,:,:7]-a_tr_o[:,:,:7])[m]; v = vn_tr[m]; a0 = a_tr_o[:,:,:7][m]
    sat = (np.abs(a0)>0.99).mean()
    # braking index: fraction of nonzero changes opposing velocity, weighted
    nz = np.abs(da)>0.02
    brake = (np.sign(da[nz])*np.sign(v[nz])<0).mean() if nz.any() else np.nan
    corr = np.corrcoef(da.ravel(), v.ravel())[0,1]
    print(f"TRAIN {nm:14s}: n={m.sum():5d} mean|da|={np.abs(da).mean():.3f} sat frac={sat:.2f} frac changed>0.02={nz.mean():.2f} opposing-v among changed={brake:.2f} corr(da,v)={corr:+.3f}")
vn_tg = (tg['obs'][:,:,35:42]-mu[35:42])/sd[35:42]
for k,nm in enumerate(names):
    m = lab_tg==k
    da = (A_tg_e[:,:,:7]-a_tg_o[:,:,:7])[m]; v = vn_tg[m]; a0 = a_tg_o[:,:,:7][m]
    nz = np.abs(da)>0.02
    brake = (np.sign(da[nz])*np.sign(v[nz])<0).mean() if nz.any() else np.nan
    corr = np.corrcoef(da.ravel(), v.ravel())[0,1]
    print(f"TARGET {nm:14s}: n={m.sum():5d} mean|da|={np.abs(da).mean():.3f} sat frac={(np.abs(a0)>0.99).mean():.2f} frac changed>0.02={nz.mean():.2f} opposing-v among changed={brake:.2f} corr(da,v)={corr:+.3f}")
# per-joint linear sensitivity of joint command j to its own velocity reading (train, unsaturated states): finite-difference
o = tr['obs'][lab_tr==0]; idx = np.random.RandomState(0).choice(len(o), 3000, replace=False); o = o[idx]
base = policy_forward(Wo, o)[-1]
print('\nown-velocity sensitivity d a_j / d v_j(norm) on approach states (median over states, unsaturated only):')
for j in range(7):
    oo = o.copy(); oo[:,35+j] += 0.5*sd[35+j]
    out = policy_forward(Wo, oo)[-1]
    uns = np.abs(base[:,j])<0.95
    print(f'  j{j}: {np.median((out[uns,j]-base[uns,j])/0.5):+.3f}  (n uns {uns.sum()})')
```