HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

Fix A2 removes 97% of the bias-induced action error on the target observations (0.070→0.0022) and 98% on all 100 training initial states with the bias synthetically applied (0.070→0.0012, gripper-sign disagreement 0.04%), beating the point-Taylor Fix A on every phase. I'll save A2 as the submitted edit (keeping A in /work/best_1 and A2 in /work/best_2), re-verify from the saved tensors, record the derivation parameters, and update the notes. After that I'll look at the noise distribution and the hidden-layer equivalence (the edit should make hidden activations on target observations match those of the original policy on true observations) as a final internal check.

```python
save_edit('W0', W_A2['W0']); save_edit('b0', W_A2['b0'])
Wc = current_weights()
A_chk = fwdc(Wc, Otg)
print('saved A2: mean|A-A_ref| target', np.abs(A_chk-A_ref).mean(), ' arm', np.abs(A_chk-A_ref)[...,:7].mean())
os.makedirs('/work/best_2', exist_ok=True)
for fn in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',fn), '/work/best_2/')
np.savez('/work/fixA2_params.npz', S=S, k=k_, qbar=qbar, b=b)
# hidden-layer equivalence: h0 of edited policy on target obs vs h0 of original on de-biased target obs
_,_,h0e,_,h1e,_ = policy_forward(Wc, Otg.reshape(-1,64)); _,_,h0r,_,h1r,_ = policy_forward(W, Otg_db.reshape(-1,64)); _,_,h0o,_,h1o,_ = policy_forward(W, Otg.reshape(-1,64))
print('h0: mean|edited-ref|', np.abs(h0e-h0r).mean(), ' mean|orig-ref|', np.abs(h0o-h0r).mean(), '| h1:', np.abs(h1e-h1r).mean(), np.abs(h1o-h1r).mean())
# noise distribution check (pre-contact steps 5-45, residual after bias)
e_all = (err - err.mean(1,keepdims=True)).reshape(-1,3)
from scipy.stats import kurtosis
print('noise std per axis', e_all.std(0), 'excess kurtosis', kurtosis(e_all,axis=0), 'corr xy,xz,yz', np.corrcoef(e_all.T)[[0,0,1],[1,2,2]])
notes_add = f"""
## Fix A2 (SAVED, run 23) — replaces A; same structure, better estimator of the gripper-frame bias
- R(q)^T b is quadratic in q=(x,y,z,w); using the unit-norm constraint substitute y^2+z^2 = 1-x^2-w^2 in g_x (x~0.97 has
  small spread, so x carries the 2nd-order info), then linearise every monomial q_i q_j at the mean quaternion qbar
  (task steps): q_i q_j ~ qbar_i q_j + qbar_j q_i - qbar_i qbar_j.  ghat(q) = S q + k (params /work/fixA2_params.npz).
  Residual: rms 1.4 mm (y-axis 0.2 mm); grasp-time residual median 1.0 mm, 90% 3.5 mm (Taylor: 2.6/6.7; LS floor 0.4/1.1).
- Weights: b0 -= W0[:,7:10]/std_abs @ b + W0[:,0:3]/std_rel @ (S mean_q + k);  W0[:,52:56] -= W0[:,0:3]/std_rel @ S diag(std_q)
- Offline check (target obs, edited vs original-on-debiased): mean|dA| 0.0022 (orig 0.0696, A 0.0054); grip sign disagree 0.13%.
  Synthetic bias+noise on all 100 training eps: 0.0012 (orig 0.0704); grip sign disagree 0.04%.
- Copy in /work/best_2. best_1 = Fix A (Taylor).
- Selection pattern of target seeds (first 10 S = seeds<=12, first 10 F up to seed 31) suggests original target success ~65-70%.
"""
open('/work/notes.md','a').write(notes_add); print(edited())
```