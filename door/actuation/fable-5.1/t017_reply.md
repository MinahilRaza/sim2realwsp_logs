HYPOTHESIS: In the target, weaker joint stiffness and latency let the handle-contact forces drive the Panda's elbow-swivel null space (joint 0 up, joint 2 down) progressively during the turn; the policy reads the resulting posture/eef-tilt through hypersensitive normalised quaternion and joint-angle inputs as the "door opening, pull" phase and cuts joint-1 effort before the latch releases.

The level-by-level table shows a gradual, accelerating drift: at handle 0.9 rad the failing episodes have joint 0 at 0.27-0.34 rad (training 0.14 ± 0.04), the successes 0.14-0.25, with eef tilt quat_site[2] at −0.01 to −0.04 (training 0.003 ± 0.011), while the eef position stays on the same arc, so this is a swivel-null-space drift, a continuum in which the failures are the most-drifted cases. The fix I favour is to make the policy keep turning despite a drifted posture by weakening its posture pathways (W0 columns of the quaternions, possibly cos/sin). I now check per task phase (approach, turn, release/pull, open) how much the training-environment actions change for several attenuation factors, and how a[1] on the target stall observations responds, to select a factor that is safe for the training behaviour yet restores the turning effort.

```python
def phase_masks(O):
    d = np.linalg.norm(O[:, :, 10:13], axis=-1); h = O[:, :, 13]; g = O[:, :, 6]
    return {'approach': (d > 0.05) & (g < 0.3) & (h < 0.05), 'turn': (h > 0.05) & (h < 1.0) & (g < 0.08), 'release': (h >= 1.0) & (g < 0.3), 'open': g >= 0.3}
pm_tr = phase_masks(O_tr); pm_tg = phase_masks(O_tg)
base_tr_ph = {k: policy_act(W, O_tr[m]) for k, m in pm_tr.items()}
base_tg_ph = {k: policy_act(W, O_tg[m]) for k, m in pm_tg.items()}
def report(Wm, label):
    line = label
    for k in ['approach', 'turn', 'release']:
        a = policy_act(Wm, O_tr[pm_tr[k]]); mae = np.abs(a - base_tr_ph[k]).mean()
        flips = (np.sign(a) != np.sign(base_tr_ph[k])).mean()
        line += f' | tr-{k} MAE {mae:.3f} signflip {flips:.2f}'
    a_st = policy_act(Wm, Ost)
    a_sc = policy_act(Wm, O_tg[tg['success']][pm_tg['turn'][tg['success']]])
    base_sc = policy_act(W, O_tg[tg['success']][pm_tg['turn'][tg['success']]])
    line += f' | tg-stall a0 {a_st[:,0].mean():+.2f} a1 {a_st[:,1].mean():+.2f} a2 {a_st[:,2].mean():+.2f} | tg-succ-turn MAE {np.abs(a_sc-base_sc).mean():.3f}'
    print(line)
report(W, 'original      ')
for s in [0.5, 0.35, 0.25, 0.0]:
    Wm = {k: v.copy() for k, v in W.items()}; Wm['W0'][:, 52:60] *= s
    report(Wm, f'quats s={s:.2f}  ')
for s in [0.5, 0.25]:
    Wm = {k: v.copy() for k, v in W.items()}; Wm['W0'][:, 52:60] *= s; Wm['W0'][:, 21:35] *= s
    report(Wm, f'quats+cs s={s:.2f}')
```