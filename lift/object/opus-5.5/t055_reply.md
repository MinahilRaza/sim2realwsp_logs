HYPOTHESIS: The target cube is larger and much heavier. In carry, the extra payload torque makes the arm sag (~3.5 mm), and the network's reaction to the larger cube's wider finger reading lowers it a further few mm. Weak target episodes end at the 0.84 m threshold; ep2 fails separately from an approach collision.

Around gate-on, the policy's own joint-1 action swings from +0.85 (pressing down) to about −0.9 (lifting), and is often saturated in training. In target that lift command is visibly weaker (about −0.35 to −0.6 vs −0.85 in train, 8–14 steps after gate-on). That fits the network reading the wider fingers as "not fully closed yet". E2's increment (−0.135 on j1) is small next to these actions. A ×2.6 scale (−0.24) would match the policy's typical carry actions, which is too large a behavioural change to justify without a simulator, so I drop it. To decide between E1 and E2 on causes rather than on a tuned factor, I will build the perception part as an anticipation term in the network's own terms. F_size is the median carry-phase action change the network itself produces when its finger reading is size-recalibrated (R_clo), arm joints only, gripper command excluded. It is added through the same grasp-mode gate as E1, so approach and regrasp states are untouched. I will report its predicted equilibrium displacement (x, y, z) in both environments and the approach change of E1+F_size. If E1+F_size gives about the same height margin as E2 with small lateral shifts, E2's extra 0.45·dA is supported as standing for the size-perception correction. If not, the comparison shows which is better.

```python
def gated(F, base=orig, unit=125):
    Wd = dict(base); W2n = base['W2'].copy(); b2n = base['b2'].copy()
    W2n[:7, unit] += F/2; b2n[:7] += F/2
    Wd['W2'] = W2n; Wd['b2'] = b2n; return Wd
A_rc_tg = act(W_r, O_tg); A_rc_tr = act(W_r, O_tr)
cr_tg = (h1tg[:,:,125] > 0.9) & (O_tg[:,:,2] > 0.83); cr_tr = (h1tr[:,:,125] > 0.9) & (O_tr[:,:,2] > 0.83)
F_size = np.median((A_rc_tg - A0['target'])[cr_tg][:, :7], 0)
F_size_tr = np.median((A_rc_tr - A0['train'])[cr_tr][:, :7], 0)
print('F_size (target carry, median):', F_size.round(4), ' Jz.F %.4f' % (Jz@F_size))
print('same response in train carry  :', F_size_tr.round(4))
def ep_disp(Wd, O, h):
    out_ = []; A1 = act(Wd, O); A_0 = act(orig, O)
    for e in range(O.shape[0]):
        s_ = carry_sel(O, h, e)
        if len(s_) < 50: continue
        Oe = O[e, s_]; F = (A1[e, s_, :7] - A_0[e, s_, :7]).mean(0)
        Me = np.zeros((7,7))
        for j_ in range(7):
            dqv = np.zeros(7); dqv[j_] = hq
            Me[:, j_] = (np.asarray(policy_forward(Wd, move_obs(Oe, dqv))[5])[:,:7].mean(0) - np.asarray(policy_forward(Wd, move_obs(Oe, -dqv))[5])[:,:7].mean(0))/(2*hq)
        dq_ = -np.linalg.solve(Me, F)
        out_.append(np.r_[e, Jk[0:3] @ dq_ * 1000, fz_ep := 0])
    return np.array(out_)
W_E1F = gated(dA + F_size)
for lab_, Wd in [('E1', Ws['E1']), ('E2', Ws['E2']), ('E1+F_size', W_E1F)]:
    for env, O, h in [('train', O_tr, h1tr), ('target', O_tg, h1tg)]:
        Dd = ep_disp(Wd, O, h)
        zf = fz[env][Dd[:,0].astype(int)] + Dd[:,3]/1000
        print(f'{lab_:10s} {env:6s} disp mm median dx {np.median(Dd[:,1]):+.1f} dy {np.median(Dd[:,2]):+.1f} dz {np.median(Dd[:,3]):+.1f} [dz min {Dd[:,3].min():.1f}] | pred final z <0.84: {(zf<0.84).sum()}/{len(zf)}, min {zf.min():.4f}, 5th pct {np.percentile(zf,5):.4f}')
evaluate(W_E1F, 'E1+F_size')
```