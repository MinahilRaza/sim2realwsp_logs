HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel "keep open while moving" cue and turns its gripper hover loop, which in train dithers the fingers at 60–70 mm during descent, into a delayed relay oscillation that closes the fingers above the carton on the first attempt.

The first-closure classification is well calibrated against reality. Recorded train gives 78 good / 6 high / 4 offset / 12 none, against 77/4/13/6 in the train-plant probe. Recorded target gives 6/12/1/1 of 20 (30% good, 60% high), against 3/72/24/1 in the target-plant probe, which is somewhat pessimistic but the same picture. Good first closures succeed more often (target 0.67, train 0.87) than high ones (target 0.50), so moving episodes from high to good should raise success. vel ×1.4 + finger predictor raises good first closures from 3 to 42 in the probe and is best across delay 1–3 and half-way stiffness. I will save it now as the current best (offline check below) and keep looking for a further improvement to the hover loop. The offline check that should hold before saving: on recorded target pre-grasp closing-window states the fraction of a7 > 0 drops substantially, grasp-hold and carry segments are essentially unchanged, and W matches the original weights so the edit is computed from the originals.

```python
import shutil, os
for k_ in NAMES:
    assert np.array_equal(W[k_], load_original(k_)), k_
QP_final = add_qpos_predictor(make_edit({'joint_vel': 1.4}), 0.1)
chg = [k_ for k_ in NAMES if not np.array_equal(QP_final[k_], W[k_])]
print('changed tensors:', chg)
# offline check before saving
a_o = policy_act(W, Sg)[:, 7]; a_e = policy_act(QP_final, Sg)[:, 7]
print('target closing-window states: frac a7>0 orig %.2f -> edit %.2f (train-orig on train states %.2f)' % ((a_o > 0).mean(), (a_e > 0).mean(), (policy_act(W, Sr)[:, 7] > 0).mean()))
pc = phase_change(QP_final, obs_tg, Lg)
print('phase effects (target):'); [print('  ', r_) for r_ in pc]
for k_ in chg:
    save_edit(k_, QP_final[k_].astype(load_original(k_).dtype))
print('edited():', edited())
os.makedirs('/work/best_1', exist_ok=True)
for f_ in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', f_), '/work/best_1/')
print(os.listdir('/work/best_1'))
# verify saved == computed
for k_ in chg:
    print(k_, 'max abs diff saved vs computed', np.abs(load(k_) - QP_final[k_]).max())
```