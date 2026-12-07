HYPOTHESIS: The policy's phase/progress cue is a posture coordinate s (eef tilt + shoulder/elbow swivel) that in training rises monotonically from approach (−6.5) through the turn (−5→0) to pulling (+2) and open (+3.6); in the target, compliant/latent actuation drives s to +8.4 during the turn, so the policy acts as if the door were already open and stops pushing the handle before the latch releases.

The s-vs-phase table shows the posture direction d̂ is a global progress proxy, so blinding the policy to it (projection) also removes the cue it uses to stop pushing/hold once the door is open (open-phase a[1] went from −0.05 to +0.4), which is why the hinge angle — the real signal, which the original network barely reads (Δa[1] = 0.08) — must be routed in to replace it. I will implement the re-routed first layer x_eff = x + (ŝ − s)·d̂ with ŝ = a·(z_handle − z_ref) + b·(z_hinge − z_ref) chosen from phase means (turn start s = −5.06, open s = +3.6), i.e. W0[:, posture] ← W0[:, posture](I − d̂d̂ᵀ), W0[:, handle] += a·(W0 d̂), W0[:, hinge] += b·(W0 d̂), b0 adjusted for the reference offsets; then check per-phase action means and MAEs in both environments, expecting the stall to yield a[1] ≈ 1 while the open phase returns to a[1] ≈ −0.05.

```python
mean_, sd_ = NORM['obs_mean'], np.sqrt(NORM['obs_var'] + NORM['epsilon'])
def z(i, raw): return (raw - mean_[i]) / sd_[i]
# reference (late turn, s=0): handle 1.10, hinge 0.048; turn start: handle 0.0, hinge 0.002 -> s=-5.06 ; open: handle 1.56, hinge 0.40 -> s=+3.63
z_ha_ref, z_hi_ref = z(13, 1.10), z(6, 0.048)
a_coef = 5.06 / (z_ha_ref - z(13, 0.0))
b_coef = (3.63 - a_coef * (z(13, 1.56) - z_ha_ref)) / (z(6, 0.40) - z_hi_ref)
print('handle norm mean %.3f sd %.3f ; hinge mean %.3f sd %.3f' % (mean_[13], sd_[13], mean_[6], sd_[6]))
print('a_coef (per z_handle) = %.3f, b_coef (per z_hinge) = %.3f' % (a_coef, b_coef))
def reroute_W(W, cols, dvec, a_coef, b_coef, p=1.0, mu_ref_vec=mu_ref, z_ha_ref=z_ha_ref, z_hi_ref=z_hi_ref):
    Wm = {k: v.copy() for k, v in W.items()}
    dn = dvec / np.linalg.norm(dvec)
    Wc = Wm['W0'][:, cols]; g = Wc @ dn                      # per-unit gain along d̂
    Wm['W0'][:, cols] = Wc - p * np.outer(g, dn)            # remove posture sensitivity along d̂
    # s is measured relative to mu_ref: s = dn·(x_post - mu_ref). Removing p*s*dn and adding p*ŝ*dn:
    Wm['W0'][:, 13] += p * g * a_coef
    Wm['W0'][:, 6] += p * g * b_coef
    Wm['b0'] += p * g * (dn @ mu_ref_vec - a_coef * z_ha_ref - b_coef * z_hi_ref)
    return Wm
W_rr = reroute_W(W, post_cols, d_fail, a_coef, b_coef, 1.0)
# check: predicted s_hat vs s per phase on training
s_hat_tr = a_coef * (Xall_tr[:, 13] - z_ha_ref) + b_coef * (Xall_tr[:, 6] - z_hi_ref)
for nm, m in bins: print(f'{nm:20s} s {s_tr[m].mean():+.2f}  s_hat {s_hat_tr[m].mean():+.2f}')
print('target stall: s %.2f s_hat %.2f' % (s_tg[m_tg.ravel()].mean(), (a_coef * (Xall_tg[m_tg.ravel(), 13] - z_ha_ref) + b_coef * (Xall_tg[m_tg.ravel(), 6] - z_hi_ref)).mean()))
full_report(W_rr, 'reroute p=1')
for nm, Wc in [('original', W), ('reroute p=1', W_rr)]:
    print('==', nm)
    for k in phases:
        print(f'  {k:9s} train {policy_act(Wc, O_tr[pm_tr[k]]).mean(0).round(2)}   target {policy_act(Wc, O_tg[pm_tg[k]]).mean(0).round(2)}')
```