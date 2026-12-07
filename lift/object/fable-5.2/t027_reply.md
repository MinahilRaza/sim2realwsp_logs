HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower (load against the policy's finite-gain height feedback, posture following the wider finger opening, cube sitting lower in the fingers), which leaves the cube at the edge of the 0.84 m success height, most of all in corner-to-corner grasps; in addition the policy's sideways alignment leaves the grip site up to 1.6 cm short of cubes on the +y side, a weakness that exists in training too and that the larger cube makes more frequent and harder to recover from.

The dependence of the lift command on finger opening is spread through the network: 201 of 256 first-layer units read the fingers, and in the second layer the net effect of -0.017 is a small difference between -0.126 and +0.109 summed over many units, with 19 units needed for half of the negative part. There is no small pathway to cut, so I will not try to remove that dependence and will use the single grasp-mode lift boost. Before saving it, the check I require is this: on recorded target holds the predicted cube height is at least about 0.85 m in every episode; reach actions are essentially unchanged in both environments; during closing and lift-off the change is a push in the lift direction only; and the edited policy's height feedback at the new equilibrium is as stiff as the original, so the boost does not weaken or destabilise the hold. I will run these checks for four and five times the load difference, over all held training episodes as well, and include a sensitivity test in which the boost is 30% weaker or stronger than intended.

```python
def full_eval(Wn, label):
    out = {}
    for nm, o, hm, Kinv in [('target', tg['obs'], hold_tg2, Kinv_tg), ('train', tr['obs'], hold_tr2, Kinv_tr)]:
        rows = []
        for e in range(o.shape[0]):
            m = hm[e].copy(); m[:300] = False
            if m.sum() < 100: continue
            S = o[e][m]
            dq, rr = solve_equilibrium(Wn, S, mean_act(W, S)[:7], Kinv)
            dp = Jp @ dq
            Ssh = shift_config(S, dq)
            g = policy_forward(Wn, Ssh)[4][:, 125]
            a_new = np.clip(policy_forward(Wn, Ssh)[-1], -1, 1)
            rows.append(dict(ep=e, dx=dp[0] * 1000, dy=dp[1] * 1000, dz=dp[2] * 1000, cube_z0=S[:, 2].mean(), cube_z=S[:, 2].mean() + dp[2], eef_z=S[:, 47].mean() + dp[2],
                             opening=(S[:, 56] - S[:, 57]).mean(), gate=(1 + g.mean()) / 2, resid=rr, a7=a_new[:, 7].mean(), a7neg=(a_new[:, 7] < 0).mean(), sat=(np.abs(a_new[:, :7]) >= 1).mean()))
        out[nm] = pd.DataFrame(rows)
    t, r = out['target'], out['train']
    print('%s' % label)
    print('  TARGET (%d held eps): dz mean %+.1f mm [%+.1f, %+.1f]; cube_z mean %.4f, min %.4f, n<0.850: %d; eef_z mean %.4f max %.4f; gate mean %.3f min %.3f; max resid %.4f' % (
        len(t), t.dz.mean(), t.dz.min(), t.dz.max(), t.cube_z.mean(), t.cube_z.min(), (t.cube_z < 0.85).sum(), t.eef_z.mean(), t.eef_z.max(), t.gate.mean(), t.gate.min(), t.resid.max()))
    print('  TRAIN  (%d held eps): dz mean %+.1f mm [%+.1f, %+.1f]; cube_z mean %.4f, min %.4f, n<0.850: %d; eef_z mean %.4f max %.4f; gate mean %.3f min %.3f; max resid %.4f' % (
        len(r), r.dz.mean(), r.dz.min(), r.dz.max(), r.cube_z.mean(), r.cube_z.min(), (r.cube_z < 0.85).sum(), r.eef_z.mean(), r.eef_z.max(), r.gate.mean(), r.gate.min(), r.resid.max()))
    return out

def side_effects(Wn):
    for nm, o, ph, S_lo in [('train', tr['obs'], ph_tr, S_lo_tr), ('target', tg['obs'], ph_tg, S_lo_tg)]:
        late = ph[0].copy(); late[:, :15] = False; early = ph[0].copy(); early[:, 15:] = False
        for pn, S in [('reach t>=15', o[late]), ('reach t<15', o[early]), ('on-table after contact', o[ph[1]]), ('closing->lift-off', S_lo)]:
            a0 = np.clip(policy_forward(W, S)[-1], -1, 1); a1 = np.clip(policy_forward(Wn, S)[-1], -1, 1); d = a1 - a0
            print('    %-6s %-23s n=%5d: mean|d arm| %.4f, 99th pct max-joint |d| %.3f, d lift cmd %+.4f, d sideways cmd %+.4f, max|d a7| %.4f' % (nm, pn, len(S), np.abs(d[:, :7]).mean(), np.percentile(np.abs(d[:, :7]).max(1), 99), (d[:, :7] @ Jz).mean(), (d[:, :7] @ Jp[1]).mean(), np.abs(d[:, 7]).max()))

results = {}
for k in [4, 5]:
    Wk = boost_edit(W, [125], k * f_load)
    results[k] = full_eval(Wk, '\n=== A1: unit 125 boost, f = %d x d_load ===' % k)
    side_effects(Wk)
    # stiffness of the edited policy at the new equilibrium (all target hold states shifted by mean dq)
    dq_mean = np.linalg.solve(K_tg, mean_act(Wk, obs_h_tg)[:7] - mean_act(W, obs_h_tg)[:7])
    for _ in range(4):
        dq_mean = dq_mean + Kinv_tg @ (mean_act(Wk, shift_config(obs_h_tg, dq_mean))[:7] - mean_act(W, obs_h_tg)[:7])
    K_new = response_matrix(Wk, shift_config(obs_h_tg, dq_mean))
    lift_dir = np.linalg.pinv(Jp) @ np.array([0, 0, 1.0])
    print('    lift stiffness (u per m): original at recorded states %.2f ; edited at new equilibrium %.2f ; smallest real part of eig(K): orig %.2f edited %.2f' % (
        Jz @ K_tg @ lift_dir, Jz @ K_new @ lift_dir, np.linalg.eigvals(K_tg).real.min(), np.linalg.eigvals(K_new).real.min()))

print('\nsensitivity: boost 30%% weaker / stronger than k=4 (i.e. k=2.8, 5.2)')
for k in [2.8, 5.2]:
    _ = full_eval(boost_edit(W, [125], k * f_load), 'k = %.1f' % k)
print('\nTARGET per-episode table for k=4:'); print(results[4]['target'].round(4).to_string(index=False))
```