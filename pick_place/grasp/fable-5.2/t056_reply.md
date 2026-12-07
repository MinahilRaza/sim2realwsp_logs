HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper (late for far cartons, throttled by the width regulator for the others), so at the arm reversal the fingers are still well above carton width, the lifting hand tips the carton, and the release is late for the same reason.

The approach geometry is similar for all carton positions in the final 15-18 steps: the hand is within about 9-20 mm horizontally of the carton by 18 steps before the reversal (far cartons 20 mm, near 13 mm, mid 9 mm) and descends almost purely along the carton from then on, though for far cartons the gripper is tilted about 41 degrees from vertical instead of 19-26. So starting the close about 17-20 steps before the reversal is physically feasible in all groups; the off-centre finger just pushes the carton top by at most the sideways offset (median 9 mm), as it already does in training. Now I build the closed-loop replay: the fitted slow-gripper model driven by the policy's own a7, evaluated on the recorded training arm states with the gripper observations replaced by the simulated ones. First I calibrate how recorded finger velocity relates to the per-step change of opening, then validate the replay with the original weights against the 20 real target episodes. If the replayed opening matches the recorded target opening up to the reversal within a few millimetres, the replay is a usable offline test for readout edits.

```python
# calibration of recorded finger velocity vs per-step opening change (target, free motion)
dw, gv = [], []
for e in range(20):
    T = int(ls_tg.t_rev.iloc[e]) - 1
    w = D['tg']['width'][e, :T+1]; o = D['tg']['obs'][e, :T+1]
    dw.append(np.diff(w)); gv.append(1000*(o[1:, 62] - o[1:, 63]))
dw = np.concatenate(dw); gv = np.concatenate(gv)
kv = float((dw*gv).sum()/(dw*dw).sum())
print('recorded opening velocity (mm/s) = %.2f x opening change per step (mm); residual RMS %.1f mm/s' % (kv, np.sqrt(np.mean((gv - kv*dw)**2))))
asym = np.mean([np.mean(D['tg']['obs'][e, :60, 60] + D['tg']['obs'][e, :60, 61]) for e in range(20)])
print('mean asymmetry of finger positions (m):', asym)
S_TG, B_TG, G_TG = fits['target']; S_TR, B_TR, G_TR = fits['train']
def replay(Wd, dd, eps, T, s=S_TG, beta=B_TG, gamma=G_TG, w_floor=None, t0=0, delta_fn=None):
    """closed-loop gripper replay on recorded arm states. Returns simulated opening [n,T+1], a7 pre [n,T], arm pre [n,T,7].
    w_floor: per-episode opening at which the carton stops the fingers (mm) or None."""
    n = len(eps); obs = dd['obs'][eps]
    w = dd['width'][eps, t0].copy(); ca = 1 - w/40.0; v = np.zeros(n)
    Wout = np.zeros((n, T+1)); Wout[:, 0] = w; A7 = np.zeros((n, T)); ARM = np.zeros((n, T, 7))
    for i in range(T):
        t = t0 + i
        o = obs[:, t].copy()
        o[:, 60] = w/2000.0; o[:, 61] = -w/2000.0
        o[:, 62] = kv*v/2000.0; o[:, 63] = -kv*v/2000.0
        p = pre_out(Wd, o)
        A7[:, i] = p[:, 7]; ARM[:, i] = p[:, :7]
        ca = np.clip(ca + s*np.sign(p[:, 7]), -1, 1)
        v = beta*v + gamma*(40*(1 - ca) - w)
        wn = w + v
        hi = wn > 80.0; wn[hi] = 80.0; v[hi] = 0
        if w_floor is not None:
            lo = wn < w_floor; v[lo] = (w_floor - w)[lo]; wn[lo] = w_floor[lo]
        w = wn; Wout[:, i+1] = w
    return Wout, A7, ARM
# validation: replay matched training episodes with the slow gripper and the ORIGINAL weights; compare with the recorded target opening
seeds = ls_tg.seed.values; eps_tr = np.array([int(np.where(D['tr']['seed'] == s)[0][0]) for s in seeds])
Wsim, A7sim, ARMsim = replay(W, D['tr'], eps_tr, 160)
rows = []
for i, s in enumerate(seeds):
    trv_tg = int(ls_tg.t_rev.iloc[i]); trv_tr = int(ls_tr.t_rev.iloc[eps_tr[i]])
    T = min(trv_tg, trv_tr)
    err = Wsim[i, :T+1] - D['tg']['width'][i, :T+1]
    rows.append(dict(seed=int(s), t_rev_tr=trv_tr, t_rev_tg=trv_tg, w_tg_at_T=D['tg']['width'][i, T], w_sim_at_T=Wsim[i, T], rms=np.sqrt(np.mean(err**2)), maxabs=np.abs(err).max(),
                     held_tg=ls_tg.held.iloc[i], grasp_w_tr=ls_tr.grasp_w.iloc[eps_tr[i]]))
V = pd.DataFrame(rows); print(V.round(1).to_string())
print('replay vs recorded target opening at the (earlier) reversal step: mean abs error %.1f mm, corr %.2f' % ((V.w_tg_at_T - V.w_sim_at_T).abs().mean(), np.corrcoef(V.w_tg_at_T, V.w_sim_at_T)[0, 1]))
```