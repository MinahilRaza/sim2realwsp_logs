HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel "keep open while moving" cue and turns its gripper hover loop into a delayed relay oscillation that closes the fingers above the carton on the first attempt.

The current best edit is saved (/work/edited and /work/best_1: W0 and b0 only). It rescales the joint_vel input columns ×1.4 and adds a 0.1 s finger-position predictor (gripper_qpos + τ·gripper_qvel). The offline check behaved as predicted. Tentative closing commands in recorded target closing-window states drop from 39% to 13% (train level 32%), grasp-before-lift states are essentially unchanged (0.4% → open), and carry states only shift toward holding slightly longer. About half of first closures on the target plant are still high in the probe, so the hover loop remains the weak point. I will test two ways to stabilise it on top of the saved edit. One is a stronger finger-velocity brake (gripper_qvel ×1.5, ×2), which acts only while the fingers move. The other is a constant opening-reading offset of −10 mm, which raises the hover set point but also alters how the policy reads a real grasp. Each is run through the calibrated closure probe on the varied plants and through the open-loop phase check. If the offset raises good closures but flips grasp-hold states to open, it is unsafe and I will reject it. If the velocity brake helps without side effects, it is a candidate addition.

```python
with open('/work/notes.md', 'a') as f_:
    f_.write('''
## Saved edit best_1 (run 75): W0,b0 = make_edit({'joint_vel':1.4}) then add_qpos_predictor(tau=0.1 s) [W0 qvel cols += W0 qpos cols*tau*sd_v/sd_p; b0 += W0 qpos*tau*mu_v/sd_p]
- Calibrated first-closure probe (rec train 78/6/4/12 good/high/offset/none vs probe 77/4/13/6; rec target 6/12/1/1 of 20 vs probe 3/72/24/1):
  good first closures (of 100) tg d2/d1/d3/mid-stiff: orig 3/6/4/21 -> best_1 42/72/43/52. Train plant: 77 -> 25 (40 never close: edit is soft-plant specific).
- Recorded: good first closure success target .67 (n6) train .87; high .50 (n12). Final descent 3x slower (joint1 down .62x vs joint3 up .76x), arm saturated -> output gain useless.
- Rejected: B output gain (x1.4, x2), b7 bias (-0.2..-0.4), gqvel gain alone, joint_acc scaling, joint-pos predictor (no effect), vel>=1.6 (offset/stall, breaks train).
- Offline check at save: closing-window a7>0 frac target 0.39 -> 0.13 (train 0.32); grasp-nolift ->open 0.4%; carry only ->close 4.5%.
''')
def add_open_offset(Wd, delta_mm):
    W_ = {k: v.copy() for k, v in Wd.items()}
    d = delta_mm / 2000.0  # per finger (m)
    W_['b0'] = W_['b0'] + W_['W0'][:, 60] * (-d) / sdv[60] + W_['W0'][:, 61] * (+d) / sdv[61]
    return W_
def gq_scale(Wd, s):
    W_ = {k: v.copy() for k, v in Wd.items()}
    for j in [62, 63]:
        W_['b0'] = W_['b0'] + W_['W0'][:, j] * ((s - 1) * mu[j] / sdv[j]); W_['W0'][:, j] = W_['W0'][:, j] * s
    return W_
C8 = OrderedDict([('best_1', QP_final), ('best_1+gq1.5', gq_scale(QP_final, 1.5)), ('best_1+gq2', gq_scale(QP_final, 2.0)), ('best_1+off10', add_open_offset(QP_final, 10.0))])
plants_y = OrderedDict([('tg d2', (JM_tg, 2, 'tg')), ('tg d1', (JM_tg, 1, 'tg')), ('tg d3', (JM_tg, 3, 'tg')), ('mid d2', (JM_mid, 2, 'tg')), ('train', (JM_tr, 0, 'tr'))])
print('cell = good/high/offset/none first closures (of 100)')
print('%-14s' % '' + ''.join('%-16s' % p for p in plants_y))
for k, Wd_ in C8.items():
    cells = []
    for pl in plants_y.values():
        cnt, ms, _ = closure_summary(Wd_, *pl); cells.append('%2d/%2d/%2d/%2d' % (cnt['good'], cnt['high'], cnt['offset'], cnt['none']))
    print('%-14s' % k + ''.join('%-16s' % c_ for c_ in cells))
for k in ['best_1+gq2', 'best_1+off10']:
    print('phase effects vs ORIGINAL,', k); [print('  ', r_) for r_ in phase_change(C8[k], obs_tg, Lg)[2:4]]
```