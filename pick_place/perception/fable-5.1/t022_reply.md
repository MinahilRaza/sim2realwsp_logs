HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

The analytic constrained linearisation (closed-form quadratic R(q)^T b, unit-norm substitution y²+z² = 1−x²−w², monomials linearised at the mean quaternion) reduces the residual to 1.4 mm rms (0.2 mm on the sensitive gripper-y axis), with grasp-time residual median 1.0 mm and 90th percentile 3.5 mm, versus 2.6/6.7 mm for the point-Taylor version — a cleaner approximation across the orientation range the task produces, derived without any fitting. I now build Fix A2 from these slopes (same structure: b0 shift + W0 eef_quat columns), run the same offline equivalence check on the target observations (edited policy on raw biased obs vs original policy on exactly de-biased obs) per phase, and save it if it beats Fix A.

```python
def make_edit_lin(S, k):
    Wrel = W0o[:,0:3]/std_rel[None,:]; Wabs = W0o[:,7:10]/std[7:10][None,:]
    Wn = W0o.copy(); Wn[:,52:56] = W0o[:,52:56] - Wrel@(S*std_q[None,:])
    bn = b0o - Wabs@b - Wrel@(S@mean_q + k)
    We = dict(W); We['W0']=Wn; We['b0']=bn; return We
W_A2 = make_edit_lin(S, k_)
A_A2 = fwdc(W_A2, Otg)
for nm,mk in [('pre-grasp',mask_pre_tg),('grasp',ph_tg[:,:,1]),('carry',ph_tg[:,:,3]),('place',ph_tg[:,:,4]),('all',np.ones_like(mask_pre_tg))]:
    for lbl,Ax in [('orig',A_orig),('A Taylor',A_A),('A2 analytic',A_A2)]:
        d = np.abs(Ax-A_ref)[mk]
        print(f'{nm:10s} {lbl:12s} mean|dA| arm {d[:,:7].mean():.4f} grip {d[:,7].mean():.4f} | grip sign disagree {(np.sign(Ax[...,7])!=np.sign(A_ref[...,7]))[mk].mean()*100:.2f}%  max arm {d[:,:7].max():.3f}')
# simulate the same check on TRAINING obs with synthetic bias+noise (covers 100 initial states):
P_tr = perturbed(O, True, True, 0.003, seed=3)     # training obs as the target would report them
A_ref_tr = fwdc(W, perturbed(O, False, False, 0.003, seed=3))   # original policy with noise only (ideal: bias removed)
for lbl,Wx in [('orig',W),('A Taylor',W_A),('A2 analytic',W_A2)]:
    Ax = fwdc(Wx, P_tr); d=np.abs(Ax-A_ref_tr)
    print(f'train-synth {lbl:12s} mean|dA| arm {d[mask_task][:,:7].mean():.4f} grip {d[mask_task][:,7].mean():.4f} | grip sign disagree {(np.sign(Ax[...,7])!=np.sign(A_ref_tr[...,7]))[mask_task].mean()*100:.2f}%')
print('|dW0 quat cols| A2', np.linalg.norm(W_A2['W0'][:,52:56]-W0o[:,52:56],axis=0), ' |db0| mean', np.abs(W_A2['b0']-b0o).mean())
```