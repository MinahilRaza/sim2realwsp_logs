HYPOTHESIS: The policy relies on arm posture (eef quaternions, joint cos/sin) as a proxy for task phase; the target's compliant, delayed actuation shifts the posture 3-4 sigma during the handle turn, flipping many saturated hidden units into the "door opening / pull" pattern and suppressing joint-1 effort before the latch releases.

The a[1] drop is distributed over dozens of hidden units that flip sign between the training turn phase and the target stall (e.g. unit 174: −0.97→+0.60, unit 192: +0.95→−0.39), so no single-unit surgery exists; the common driver is the out-of-range posture inputs. A cause-level edit is therefore to reduce how strongly the policy reads posture through the input pathway (W0 columns for the quaternion and/or cos/sin features), so that task-space cues (handle/hinge angles, eef–handle offsets) dominate. I will test attenuation factors (1, 0.5, 0.25, 0) on those column groups: a good edit should restore a[1] ≈ 1 on the target stall observations while changing the actions on the 100 training rollouts only slightly (small MAE, few sign flips), especially in the approach and pull phases.

```python
def act_with_W0_scale(cols, s, O):
    Wm = {k: v.copy() for k, v in W.items()}
    Wm['W0'][:, cols] *= s
    return policy_act(Wm, O)
rng = np.random.default_rng(1)
sub = rng.choice(100*500, 20000, replace=False)
Otr_all = O_tr.reshape(-1, 64)[sub]; base_tr = policy_act(W, Otr_all)
Ost = O_tg[m_tg]; Oturn_tg = O_tg[mt_tg]; Oturn_tr = O_tr[mt_tr]
groups = {'quats': list(range(52, 60)), 'cos+sin': list(range(21, 35)), 'quats+cos+sin': list(range(21, 35)) + list(range(52, 60)), 'quats+cos+sin+jpos': list(range(14, 35)) + list(range(52, 60))}
for nm, cols in groups.items():
    for s in [0.5, 0.25, 0.0]:
        a_tr = act_with_W0_scale(cols, s, Otr_all); a_st = act_with_W0_scale(cols, s, Ost)
        mae = np.abs(a_tr - base_tr).mean(0)
        print(f'{nm:20s} s={s:4.2f} | train MAE per action {mae.round(2)} mean {mae.mean():.3f} | target stall a0 {a_st[:,0].mean():+.2f} a1 {a_st[:,1].mean():+.2f} a2 {a_st[:,2].mean():+.2f} a3 {a_st[:,3].mean():+.2f} a5 {a_st[:,5].mean():+.2f} a7 {a_st[:,7].mean():+.2f}')
```