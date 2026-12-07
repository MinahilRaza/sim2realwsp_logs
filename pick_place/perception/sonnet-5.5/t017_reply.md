HYPOTHESIS: The only target difference is the corrupted carton-position observation (constant world bias b ≈ (+1.49, +1.50, 0) cm plus about 3 mm white noise, in milk_pos and, rotated by the gripper orientation, in milk_to_eef_pos). The policy aims its grasp 2.1 cm off the real carton.

The first-order Taylor model of the gripper-frame bias R(q)^T b in the eef_quat inputs is very accurate on training states: median error 1.1 mm before grasp and 0.4 mm in the 20 steps before grasp onset (90th percentile 1.2 mm), well below the 3 mm sensor noise. The constant correction is off by 9 mm median before grasp and 5 mm near grasp. The quaternion sign is consistent (qx > 0 everywhere, min 0.49), so a linear model in q is valid. I'll now build both candidate edits as weight arrays, without saving yet:
- (A) b0 −= W0[:,milk_pos]·b/sd + W0[:,m2e]·c0/sd;
- (B) the same milk_pos term plus the orientation-dependent term, putting −W0[:,m2e]·diag(1/sd_m2e)·J·diag(sd_q) into W0's eef_quat columns, with the matching constant in b0.

The offline test applies the exact target-sensor model to the 100 training rollouts. An edit that works should restore the original actions, i.e. drive |Δa| relative to the clean-observation actions toward the noise-only floor (about 0.017), especially before grasp. I'll also check how much each edit changes actions on clean training observations, which predicts the reported training-environment effect.

```python
sd = np.sqrt(NORM['obs_var']+NORM['epsilon']); mu = NORM['obs_mean']
s_m, s_p, s_q = F['milk_to_eef_pos'], F['milk_pos'], F['eef_quat']
# check clipping of relevant normalized inputs
Xn = normalize(Otr.reshape(-1,64))
print('max |x| m2e', np.abs(Xn[:,s_m]).max(0).round(2), 'milk_pos', np.abs(Xn[:,s_p]).max(0).round(2), 'quat', np.abs(Xn[:,s_q]).max(0).round(2))
W_orig = {k: load_original(k) for k in NAMES}
def make_fix(kind):
    Wd = {k: v.copy() for k,v in W_orig.items()}
    W0o = W_orig['W0']
    Dm = 1/sd[s_m]
    db = -W0o[:,s_p] @ (bvec/sd[s_p])
    if kind=='const':
        db += -W0o[:,s_m] @ (Dm*c0)
    elif kind=='linear':
        db += -W0o[:,s_m] @ (Dm*(c0 + J@(mu[s_q]-q0)))
        Wd['W0'][:,s_q] += -(W0o[:,s_m]*Dm) @ J * sd[s_q][None,:]
    Wd['b0'] = W_orig['b0'] + db
    return Wd
WA = make_fix('const'); WB = make_fix('linear')
# sanity: pre0 under fix B on perturbed obs vs original pre0 on clean obs
Opert = perturb(Otr, bvec)
rng = np.random.default_rng(1)
noise = rng.normal(0,0.003,Otr.shape[:-1]+(3,))
Opn = perturb(Otr, bvec+noise*0, 0)  # placeholder
def perturb_n(O, b, n):
    O2 = O.copy(); p = b + n
    O2[...,7:10] += p
    R = Rot.from_quat(O[...,s_q].reshape(-1,4))
    O2[...,0:3] += R.inv().apply(p.reshape(-1,3)).reshape(p.shape)
    return O2
Opn = perturb_n(Otr, bvec, noise)
Ocn = perturb_n(Otr, np.zeros(3), noise)  # noise only
res = {}
for nm, Wd in [('orig',W_orig),('A const',WA),('B linear',WB)]:
    A_b = act(Wd, Opert); A_bn = act(Wd, Opn); A_c = act(Wd, Otr)
    r = {}
    for lab, Aq in [('bias',A_b),('bias+noise',A_bn),('clean',A_c)]:
        d = np.abs(Aq-A0)
        r[lab+' pre'] = d[pre][:,:7].mean(); r[lab+' near'] = d[near][:,:7].mean(); r[lab+' post'] = d[~pre][:,:7].mean(); r[lab+' grip pre'] = d[pre][:,7].mean()
    res[nm]=r
d = np.abs(act(W_orig,Ocn)-A0); 
res['noise floor (orig, noise only)'] = {'bias+noise pre': d[pre][:,:7].mean(), 'bias+noise near': d[near][:,:7].mean(), 'bias+noise post': d[~pre][:,:7].mean(), 'bias+noise grip pre': d[pre][:,7].mean()}
pd.DataFrame(res).T.round(4)
```