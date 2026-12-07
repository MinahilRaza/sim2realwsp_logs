HYPOTHESIS: The target environment makes the arm about 0.71x as fast (joint stiffness roughly halved with critical damping, i.e. the training arm slowed in time by 0.71) and delays every action by two control steps; the policy's decisions depend on the joint speed it reads, so the slower arm produces premature gripper closing and sustained finger oscillation during the approach, which knocks the carton over or gives a bad grasp in most failed episodes; the dead time adds small oscillations but is not the main cause.

Both verifications hold. The joint-velocity inputs as read by the edited network in the target have the same spread as the training inputs (95th percentiles 2.39, 2.11, 2.42, 2.52, 2.49, 2.01, 1.94 against 2.34, 2.10, 2.39, 2.07, 2.38, 2.03, 1.91), and layer saturation moves toward the training level. The speed ratio is 0.72 in mid-approach, 0.70 at the lift and 0.69 in mid-carry, with target velocities divided by 0.71 matching the training medians joint by joint; only at the grasp is the target arm relatively faster (0.83), which is the premature closing itself. One last self-consistency check on the oscillation: a finger cycle can only persist if the policy issues close commands in the part of the cycle where the fingers are open or re-opening. I will measure, on recorded target approach states after step 25, the share of close commands conditional on the finger state (open and still, re-opening fast, closing fast) for the original and the edited network, with the training shares for the same finger states as reference. If the edited network's share in the "open or re-opening" states is at or below training, the recorded oscillation cannot sustain itself under the edit.

```python
def cond_stats(obs, out, mask, name):
    g = obs[:, :, 60]; v = obs[:, :, 62]
    conds = {'open & still (g>0.036, |v|<0.01)': (g > 0.036) & (np.abs(v) < 0.01),
             're-opening fast (v>0.02, g>0.030)': (v > 0.02) & (g > 0.030),
             'closing fast (v<-0.02)': (v < -0.02),
             'part-closed & still (g<0.032, |v|<0.01)': (g < 0.032) & (np.abs(v) < 0.01)}
    s = f'  {name:28s}'
    for k, c in conds.items():
        m = mask & c
        s += f' | {k}: n={m.sum():4d} close share {(out[m][:, 7] > 0).mean() if m.sum() else float("nan"):.2f} med {np.median(out[m][:, 7]) if m.sum() else float("nan"):+.2f}'
    print(s)

def window_mask(d, lo, margin=10):
    m = np.zeros(d['phases'].shape[:2], bool)
    for e in range(m.shape[0]):
        g = d['phase_first_step'][e, 1]; g = g if g >= 0 else 150
        m[e, lo:max(lo, g - margin)] = True
    return m
for lo in (12, 25):
    print(f'approach states from step {lo} to 10 steps before the first grasp:')
    cond_stats(obs_tg, base_out, window_mask(tg, lo), 'target original')
    cond_stats(obs_tg, oX_tg, window_mask(tg, lo), 'target edited')
    cond_stats(obs_tr, bt_all, window_mask(tr, int(round((lo - 2) * 0.71))), 'training (slowed-time window)')
# how the share evolves in time for 'open & still or re-opening' states
g = obs_tg[:, :, 60]; v = obs_tg[:, :, 62]
openish = ((g > 0.036) & (np.abs(v) < 0.01)) | ((v > 0.02) & (g > 0.030))
print('\nclose-command share in open/re-opening finger states by step window (target recorded states): original | edited')
for a, b in ((5, 12), (12, 20), (20, 30), (30, 45), (45, 60), (60, 90)):
    m = np.zeros((20, 500), bool); m[:, a:b] = True; m &= window_mask(tg, 5) & openish
    print(f'   steps {a}-{b}: n={m.sum():4d}  {(base_out[m][:, 7] > 0).mean():.2f} | {(oX_tg[m][:, 7] > 0).mean():.2f}')
```