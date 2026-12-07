HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. With arm actions saturated, the hand descends ~3× slower, and the policy's delay-corrected closing pulses overshoot below the carton width while the fingers are still above it, which pushes or topples the carton. Some episodes may also fail later, in lift, carry or release.

The probe sources confirm what my closed-loop model does. It has per-joint linear step maps with the 2-step action queue, a sign-integrating gripper (0.25 per step), a fitted finger response and per-episode kinematic maps. The carton is held fixed, so it covers the approach and closing decision only, not toppling or later phases. Before choosing a fix I need the full failure breakdown: which target failures are pre-grasp topples (eps 1, 2, 10, 16, 18 by pre-grasp tilt) and what happens in eps 5, 9, 13, 19, which grasp but fail. If those four fail later (drops during lift/carry, or bad release), a fix aimed only at the gripper onset would cap the gain at about +5 of 20. I will print the phase first-steps for all 20 target episodes next to their matched train episodes. For failing grasped episodes I will add grasp-onset counts and the final carton position.

```python
import pandas as pd
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.columns.tolist())
pn = ['reach', 'grasp', 'lift', 'carry', 'place', 'back_off']
rows_ = []
for e in range(20):
    g_on = np.sum(np.diff(ph_tg[e, :, 1].astype(int)) == 1) + int(ph_tg[e, 0, 1])
    g_on_tr = np.sum(np.diff(ph_tr[e, :, 1].astype(int)) == 1) + int(ph_tr[e, 0, 1])
    fin = obs_tg[e, -1, 7:10]
    rows_.append([e, int(tg['success'][e]), *tg['phase_first_step'][e], g_on, int(tr['success'][e]), *tr['phase_first_step'][e], g_on_tr,
                  round(fin[0], 3), round(fin[1], 3), round(fin[2], 3), round(tiltdeg(obs_tg[e, -1]), 0)])
dfp_ = pd.DataFrame(rows_, columns=['ep', 'S_tg'] + [p + '_tg' for p in pn] + ['nG_tg', 'S_tr'] + [p + '_tr' for p in pn] + ['nG_tr', 'fx', 'fy', 'fz', 'ftilt'])
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(dfp_.to_string(index=False))
# grasp continuity in target failures that did grasp
for e in [5, 9, 13, 19]:
    gs = ph_tg[e, :, 1].astype(int); on = np.where(np.diff(gs) == 1)[0] + 1; off = np.where(np.diff(gs) == -1)[0] + 1
    print(e, 'grasp on:', on[:8], 'off:', off[:8], 'lift steps:', ph_tg[e, :, 2].sum(), 'carry steps:', ph_tg[e, :, 3].sum(),
          'max milk z %.3f' % obs_tg[e, :, 9].max())
```