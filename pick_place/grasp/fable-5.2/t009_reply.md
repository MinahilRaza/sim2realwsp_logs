HYPOTHESIS: The target gripper's command integrator is about 3.3x slower; the policy only succeeds there when it happens to pre-close the fingers during the approach, and it fails when it starts closing from fully open (grip arrives after the lift has started) or when the release lags the open command by about 17 steps instead of 5 (carton carried past the compartment).

The approach traces reveal something important: the policy already has a "pre-close" behaviour, a sign-dithering width regulator during the descent (the gripper output hovers around zero and alternates sign, narrowing the opening to 55–65 mm before the firm close). In seeds 2 and 15 this happens in training and, with the slow gripper, the regulator simply commands "close" more continuously, so the target fingers arrive at a similar width and the grasp works. In seeds 0, 3, 4, 18 there is no pre-closing (opening still 79.8 mm at the firm close), and those are the grasp failures or late grasps. So the gripper read-out itself is where anticipation lives, and it is a closed loop on finger opening, which is robust to gripper speed. Next I need the timing statistics: in training, how the gripper pre-activation evolves before the firm close and before the release, how wide the fingers are at the firm close, and whether the opening at firm-close time predicts target failure. I will align all training episodes on the firm-close step and on the release (first sustained negative command after the grasp) and print the averaged pre-activation profiles and spreads.

```python
def first_run(mask, start, run):
    for t in range(start, len(mask) - run):
        if mask[t:t + run].all():
            return t
    return -1

def events(Z, O, P):
    E = Z.shape[0]
    tc = np.full(E, -1); to = np.full(E, -1); trel = np.full(E, -1)
    for e in range(E):
        tc[e] = first_run(Z[e, :, 7] > 0, 20, 5)
        if tc[e] < 0: continue
        # release command: first sustained (3 steps) negative gripper command at least 8 steps after firm close
        to[e] = first_run(Z[e, :, 7] < 0, tc[e] + 8, 3)
        if to[e] < 0: continue
        # physical release: first step after t_open where the opening has grown 3 mm above its value at t_open
        w = finger_width(O[e])
        g = np.where(w[to[e]:] > w[to[e]] + 0.003)[0]
        trel[e] = to[e] + g[0] if len(g) else -1
    return tc, to, trel

tc_tr, to_tr, trel_tr = events(Z_tr, O_tr, tr['phases'])
tc_tg, to_tg, trel_tg = events(Z_tg, O_tg, tg['phases'])
ok_tr = tr['success'] & (tc_tr > 0) & (to_tr > 0)
print('train: firm close step median', np.median(tc_tr[ok_tr]), ' open cmd step median', np.median(to_tr[ok_tr]),
      ' release lag (open cmd -> fingers moving 3mm) median', np.median((trel_tr - to_tr)[ok_tr & (trel_tr > 0)]),
      ' 10-90 pct', np.percentile((trel_tr - to_tr)[ok_tr & (trel_tr > 0)], [10, 90]))
gl = (tg['phase_first_step'][:, 2] > 0) & (to_tg > 0)
print('target (episodes that lifted): release lag', (trel_tg - to_tg)[gl], ' success', tg['success'][gl])

# width at firm close vs outcome
w_tc_tr = np.array([finger_width(O_tr[e, tc_tr[e]]) * 1000 if tc_tr[e] > 0 else np.nan for e in range(100)])
w_tc_tg = np.array([finger_width(O_tg[e, tc_tg[e]]) * 1000 if tc_tg[e] > 0 else np.nan for e in range(20)])
print('\ntrain: opening at firm close (mm): percentiles 10/25/50/75/90', np.nanpercentile(w_tc_tr, [10, 25, 50, 75, 90]))
print('target per episode: seed, opening at firm close, grasp step, success')
for j in range(20):
    print(f'  seed {seeds_t[j]:2d} open {w_tc_tg[j]:5.1f} mm  firm close {tc_tg[j]:3d}  grasp {tg["phase_first_step"][j, 1]:4d} lift {tg["phase_first_step"][j, 2]:4d} carry {tg["phase_first_step"][j, 3]:4d} place {tg["phase_first_step"][j, 4]:4d}  {"S" if tg["success"][j] else "F"}')

# aligned profiles of gripper pre-activation in training
def aligned(Z, tev, sel, offs):
    out = []
    for e in np.where(sel)[0]:
        out.append([Z[e, tev[e] + k, 7] if 0 <= tev[e] + k < 500 else np.nan for k in offs])
    return np.array(out)
offs = np.arange(-30, 9, 2)
ac = aligned(Z_tr, tc_tr, ok_tr, offs)
ao = aligned(Z_tr, to_tr, ok_tr, offs)
print('\noffsets            :', offs)
print('train a7 pre, aligned on firm close: median', np.round(np.nanmedian(ac, 0), 2))
print('                                 10th pct', np.round(np.nanpercentile(ac, 10, 0), 2))
print('                                 90th pct', np.round(np.nanpercentile(ac, 90, 0), 2))
print('train a7 pre, aligned on open cmd  : median', np.round(np.nanmedian(ao, 0), 2))
print('                                 10th pct', np.round(np.nanpercentile(ao, 10, 0), 2))
print('                                 90th pct', np.round(np.nanpercentile(ao, 90, 0), 2))
```