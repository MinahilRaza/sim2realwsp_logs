HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the decisive quantity for the grasp is how far the finger opening still is from the carton width when the arm starts to lift, and for the release it is the 10–16 extra steps the saturated close command needs to unwind.

The matched table makes the grasp criterion concrete. In training the opening at lift onset is 0–21 mm above the final grasp width, which the fast gripper covers in at most 3 steps. In target, episodes with a deficit of 13 mm or less at lift onset succeed at the grasp (seeds 1, 2, 5, 6, 8, 11, 12, 15, 4, 17), while deficits of 15 mm or more mostly fail (0, 9, 14, 18), and lateral misalignment is mostly inside the training range (seed 10 is the exception). So the grasp side of the fix must bring the opening to within roughly 12 mm of the carton width by lift onset for every carton position, which means reaching about 58–60 mm by the firm close; training's own pre-closing aims at 55–63 mm, and the widest grasp in training is 56 mm, so that level is safe. To evaluate candidate edits I need a finger replay tool: keep the recorded arm trajectory, simulate the fingers with the fitted integrator model under the gripper commands of a given weight set (feeding the simulated finger position and velocity back into the observation). I will now fit the finger tracking and velocity-reading model on pre-contact segments and validate the replay by reproducing recorded finger traces in both environments with the original weights.

```python
def fit_track(O, A, tc, s):
    """one-step data for free motion before firm close: p_{t+1} - p_t vs (p*_t - p_t) and previous increment"""
    rowsX = []; rowsY = []; vobs = []; dps = []
    for e in range(O.shape[0]):
        T = tc[e] if tc[e] > 0 else 40
        pstar = sim_integrator(A[e, :, 7], s)
        p = O[e, :, 60]
        for t in range(1, T):
            rowsX.append([pstar[t] - p[t], p[t] - p[t - 1]]); rowsY.append(p[t + 1] - p[t])
            vobs.append(O[e, t + 1, 62]); dps.append(p[t + 1] - p[t])
    return np.array(rowsX), np.array(rowsY), np.array(vobs), np.array(dps)

models = {}
for nm, O, A, tc, s in [('train', O_tr, A_tr, tc_tr, 0.2), ('target', O_tg, A_tg, tc_tg, 0.06)]:
    X_, Y_, v_, dp_ = fit_track(O, A, tc, s)
    c, *_ = np.linalg.lstsq(X_, Y_, rcond=None)                 # descriptive 2nd-order tracking model of the fingers (data model)
    r = Y_ - X_ @ c
    kv, *_ = np.linalg.lstsq(dp_[:, None], v_, rcond=None)      # velocity reading vs position increment
    models[nm] = dict(s=s, a=c[0], b=c[1], kv=kv[0])
    print(f'{nm}: p[t+1]-p[t] = {c[0]:.3f}*(p*-p) + {c[1]:.3f}*(p[t]-p[t-1]);  residual RMS {np.sqrt((r**2).mean())*1000:.3f} mm;  qvel = {kv[0]:.2f} * dp (1/s), RMS {np.sqrt(((v_ - dp_*kv[0])**2).mean()):.4f} m/s')

def finger_replay(Wd, O, e, T, gm, feedback=True):
    """Replay episode e's recorded arm/carton observations for steps 0..T, simulating finger 1 position p (finger 2 = -p)
    with gripper model gm under weights Wd.  Returns simulated full opening (m) per step and the a7 pre-activations."""
    p = O[e, 0, 60]; p_prev = p; ca = 0.0
    width = np.zeros(T + 1); a7 = np.zeros(T + 1)
    for t in range(T + 1):
        o = O[e, t].copy()
        if feedback:
            v = gm['kv'] * (p - p_prev)
            o[60] = p; o[61] = -p; o[62] = v; o[63] = -v
        width[t] = 2 * p
        z = policy_forward(Wd, o[None])[5][0, 7]
        a7[t] = z
        ca = np.clip(ca + gm['s'] * np.sign(z), -1, 1)
        pstar = 0.02 * (1 - ca)
        p_new = p + gm['a'] * (pstar - p) + gm['b'] * (p - p_prev)
        p_new = np.clip(p_new, 0.0, 0.0402)
        p_prev, p = p, p_new
    return width, a7

# validation: original weights, each env with its own gripper model, compare simulated opening with recorded up to the firm close
for nm, O, tc in [('train', O_tr, tc_tr), ('target', O_tg, tc_tg)]:
    errs = []; errs_tc = []
    for e in range(O.shape[0]):
        if tc[e] < 0: continue
        w, _ = finger_replay(W, O, e, tc[e], models[nm])
        rec = finger_width(O[e, :tc[e] + 1])
        errs.append(np.abs(w - rec).max() * 1000); errs_tc.append((w[-1] - rec[-1]) * 1000)
    print(f'{nm}: closed-loop finger replay up to firm close: max abs error median {np.median(errs):.1f} mm, 90th pct {np.percentile(errs, 90):.1f} mm; error at firm close: mean {np.mean(errs_tc):+.1f}, std {np.std(errs_tc):.1f} mm')
```