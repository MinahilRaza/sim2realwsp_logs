HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower: the heavier load against the policy's finite-gain height feedback (about 3 mm), the policy's posture following the wider finger opening (0.37 mm lower per mm of opening, 2.6 mm for a face grasp and 10 mm for a corner-to-corner grasp), and the cube sitting about 3 mm lower in the fingers; this leaves the cube at the edge of the 0.84 m success height, most of all in corner-to-corner grasps; a finger collision with the larger cube during descent is a secondary failure.

Units 125 and 64 are the two largest contributors to the switch in lift command between reaching and carrying (+0.124 and +0.104 out of 0.867), and unit 125's existing output weights already point along the load direction (cosine 0.66, with its largest weight, -0.132, on joint 1, the main lifting joint). So these units are the policy's own "in grasp mode, lift" drive, and strengthening that drive is a change in how strongly the policy acts while carrying, using a pathway it already has. I now need numbers for the candidate fixes. I will build a per-episode equilibrium solver (Newton iteration on the mean clipped action over the recorded hold states, shifted rigidly through the Jacobian, so clipping is handled) and evaluate four families in both environments: the grasp-mode lift boost along the measured load vector at several strengths, scaling unit 125's own output column, finger-reading recalibration, an ungated output bias, and scaling the output rows of the lifting joints. For each I will report the predicted hover change, the predicted lowest cube height over the target episodes, and how much the actions change during the reach. The check for a good fix: predicted cube height at least about 0.85 m in every held target episode, with reach actions essentially unchanged.

```python
def solve_equilibrium(Wn, S, a_bal, Kinv, iters=8):
    dq = np.zeros(7)
    for it in range(iters):
        r = mean_act(Wn, shift_config(S, dq))[:7] - a_bal
        dq = dq + Kinv @ r
    r = mean_act(Wn, shift_config(S, dq))[:7] - a_bal
    return dq, np.abs(r).max()

def eval_edit(Wn, label, verbose=False):
    out = {}
    for nm, o, hm, Kinv, n_ep in [('target', tg['obs'], hold_tg2, Kinv_tg, 20), ('train', tr['obs'], hold_tr2, Kinv_tr, 40)]:
        dzs, dxs, czs, ress, eps = [], [], [], [], []
        for e in range(n_ep):
            m = hm[e].copy(); m[:300] = False
            if m.sum() < 100: continue
            S = o[e][m]
            a_bal = mean_act(W, S)[:7]
            dq, rr = solve_equilibrium(Wn, S, a_bal, Kinv)
            dp = Jp @ dq
            dzs.append(dp[2]); dxs.append(dp[0]); czs.append(S[:, 2].mean() + dp[2]); ress.append(rr); eps.append(e)
        out[nm] = (np.array(eps), np.array(dzs), np.array(dxs), np.array(czs), np.array(ress))
    # reach / closing side effects
    side = {}
    for nm, o, ph in [('train', tr['obs'], ph_tr), ('target', tg['obs'], ph_tg)]:
        late = ph[0].copy(); late[:, :15] = False
        a0 = np.clip(policy_forward(W, o[late])[-1], -1, 1); a1 = np.clip(policy_forward(Wn, o[late])[-1], -1, 1)
        side[nm] = (np.abs(a1 - a0)[:, :7].mean(), np.abs(a1 - a0).max(), (np.sign(a1[:, 7]) != np.sign(a0[:, 7])).mean())
    tgo, tro = out['target'], out['train']
    print('%-46s | TARGET dz mean %+5.1f mm (min %+5.1f max %+5.1f) dx %+5.1f | cube_z mean %.4f min %.4f, n<0.845: %d, n<0.850: %d /%d | TRAIN dz %+5.1f cube_z mean %.4f min %.4f | reach mean|da| tr %.4f tg %.4f, a7 flips %.3f | resid %.3f' % (
        label, tgo[1].mean() * 1000, tgo[1].min() * 1000, tgo[1].max() * 1000, tgo[2].mean() * 1000, tgo[3].mean(), tgo[3].min(), (tgo[3] < 0.845).sum(), (tgo[3] < 0.85).sum(), len(tgo[3]),
        tro[1].mean() * 1000, tro[3].mean(), tro[3].min(), side['train'][0], side['target'][0], side['target'][2], max(tgo[4].max(), tro[4].max())))
    if verbose:
        print('   target per-episode predicted cube_z:', dict(zip(tgo[0].tolist(), tgo[3].round(4).tolist())))
    return out

def boost_edit(Wd, units, f8):
    # add f8 * (1+g)/2 to the output, g = mean signed activation of the grasp-mode units
    Wn = {k: v.copy() for k, v in Wd.items()}
    for u in units:
        Wn['W2'][:, u] += gate_signs[u] * f8 / (2 * len(units))
    Wn['b2'] = Wn['b2'] + f8 / 2
    return Wn

f_load = np.zeros(8); f_load[:7] = d_load
print('reference:'); _ = eval_edit(W, 'original policy', verbose=True)
print('\nA. grasp-mode lift boost along measured load vector')
for k in [1, 2, 3, 4, 5]:
    _ = eval_edit(boost_edit(W, [125], k * f_load), 'A1 unit125, f = %d x d_load' % k)
for k in [3, 4, 5]:
    _ = eval_edit(boost_edit(W, [125, 64], k * f_load), 'A2 units125+64, f = %d x d_load' % k)
print('\nA3. scale unit 125 output column by s (bias compensated so reach is unchanged)')
for s in [1.5, 2.0, 3.0]:
    f8 = 2 * (s - 1) * W['W2'][:, 125]
    _ = eval_edit(boost_edit(W, [125], f8), 'A3 unit125 column x %.1f' % s)
print('\nB. finger reading recalibration')
_ = eval_edit(recal_scale(W, c_size), 'B1 scale finger readings x %.3f' % c_size)
_ = eval_edit(recal_shift(W, half_tg_mean - half_tr_mean), 'B2 shift finger half-opening -3.6 mm')
print('\nC. ungated output bias')
for k in [1, 4]:
    Wn = {kk: v.copy() for kk, v in W.items()}; Wn['b2'] = Wn['b2'] + k * f_load
    _ = eval_edit(Wn, 'C b2 += %d x d_load' % k)
print('\nD. scale output rows of lifting joints 1,3,5')
for s in [1.5, 2.0]:
    Wn = {kk: v.copy() for kk, v in W.items()}
    for j in (1, 3, 5):
        Wn['W2'][j] *= s; Wn['b2'][j] *= s
    _ = eval_edit(Wn, 'D rows 1,3,5 x %.1f' % s)
```