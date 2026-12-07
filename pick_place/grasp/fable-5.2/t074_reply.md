HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

The speed sweep supports an approach offset of about 0.7. At the estimated speed 0.059 the share of states where the fingers arrive within the training window (-3 to +6 steps of the reversal) rises from 25% (original) to 62%, 70% and 71% for 0.6, 0.7 and 0.8, against 86% for the fast gripper with the original weights; at 0.075 the three strengths give 73-75%, and at 0.045 they give 42-55%. Larger offsets mainly add early arrivals (more than 6 steps early: 11%, 13%, 14% at 0.059, but 24-38% at speed 0.10). With the fast training gripper the edit closes much too early (arrival in window drops from 86% to 39%), so training-environment performance will suffer, which I accept since the fix has to be tuned to the slow gripper. Next I quantify the alternatives with the same metrics so the choice is evidence-based: a plain bias shift, an input-side rescaling of the finger velocity the policy reads (x3.1, so it perceives training-like speeds), and slowing the arm by scaling its output rows, for which I first check how saturated the arm commands are.

```python
def edit_bias(Wd, delta):
    Wn = {k: np.array(v, copy=True) for k, v in Wd.items()}; Wn['b2'][7] += delta; return Wn
mean_ = np.asarray(NORM['obs_mean'], dtype=np.float64); var_ = np.asarray(NORM['obs_var'], dtype=np.float64); eps_ = float(NORM['epsilon'])
std_ = np.sqrt(var_ + eps_)
def edit_input_scale(Wd, cols, lam):
    """policy perceives lam * obs[cols] (affine remap of the normalised input: x' = lam*x + (lam-1)*mean/std)."""
    Wn = {k: np.array(v, copy=True) for k, v in Wd.items()}
    for j in cols:
        Wn['b0'] = Wn['b0'] + Wn['W0'][:, j]*(lam - 1)*mean_[j]/std_[j]
        Wn['W0'][:, j] = Wn['W0'][:, j]*lam
    return Wn
print('normalisation of gripper inputs: mean', np.round(mean_[60:64], 4), 'std', np.round(std_[60:64], 4), 'clip', NORM['clip_obs'])
cands = [('original', W), ('A+B: phase-unit edit d0.7,k2.5', edit_combined(W, 0.7, 2.5)), ('Alt-1: plain bias +0.7', edit_bias(W, 0.7)),
         ('Alt-2: finger velocity input x3.1', edit_input_scale(W, [62, 63], 3.1)), ('Alt-2 + bias +0.7', edit_bias(edit_input_scale(W, [62, 63], 3.1), 0.7))]
rows = []
for nm, Wd in cands:
    rows.append(dict(edit=nm, env='slow 0.059', **quick(Wd, S_TG, B_TG, G_TG))); rows.append(dict(edit=nm, env='fast 0.183', **quick(Wd, S_TR, B_TR, G_TR)))
print(pd.DataFrame(rows).round(2).to_string(index=False))
for nm, Wd in cands[1:]:
    print(nm); release_eval(Wd, nm)
# Alt-3: arm slow-down by scaling arm output rows: how saturated are the arm commands?
PREtr = D['tr']['PRE']; sat = {}
for nm, sl in [('approach (k=40..3)', [(int(r.ep), int(r.t_rev)-40, int(r.t_rev)-3) for _, r in ls_tr.iterrows() if r.t_rev >= 50]),
               ('lift+carry (reversal..open cmd)', [(int(np.where(D['tr']['seed'] == r.seed)[0][0]), ls_all[(True, int(r.seed))], int(r.t_open)) for _, r in Rt.iterrows()])]:
    P_ = np.concatenate([PREtr[e, a:b, :7] for e, a, b in sl])
    big = np.abs(P_).max(1)
    print('Alt-3 %s: share of steps with at least one arm command beyond +-1: %.2f; beyond +-2: %.2f; median largest |pre-activation| %.2f; share of all arm commands saturated: %.2f; with rows scaled x0.5 still saturated: %.2f'
          % (nm, (big > 1).mean(), (big > 2).mean(), np.median(big), (np.abs(P_) > 1).mean(), (np.abs(P_) > 2).mean()))
```