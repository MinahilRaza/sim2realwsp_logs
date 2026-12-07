HYPOTHESIS: The target environment's carton sits about 1.9-2.5 cm lower at its centre than in training (resting centre z 0.862 instead of 0.881), which suggests a shorter/smaller carton (or a shifted carton-centre reading), so the policy's learned grasp height relative to the reported carton centre no longer fits.

The initial difference is purely in milk_pos z: 0.8595 in all target episodes versus 0.885 in all training episodes; after settling it is 0.862 versus 0.881. Position x, y and rotation are identical. I need to distinguish between a physically smaller carton and a shifted observation. I will check: the z trajectory in the first steps, the resting height after successful placement, the finger opening (gripper_qpos) during grasp in both environments (a narrower carton would show a smaller finger gap), the grip-site height relative to the carton centre and to the floor at grasp onset, and whether milk_to_eef_pos is consistent with milk_pos and eef_pos in both environments.

```python
from scipy.spatial.transform import Rotation as Rot
print('milk z first 12 steps train ep0:', obs_tr[0, :12, 9])
print('milk z first 12 steps target ep0:', obs_tg[0, :12, 9])
# resting height after success (last step)
print('final milk z train successes: mean/min/max', obs_tr[tr['success'] > 0, -1, 9].mean(), obs_tr[tr['success'] > 0, -1, 9].min(), obs_tr[tr['success'] > 0, -1, 9].max())
print('final milk z target successes:', obs_tg[tg['success'] > 0, -1, 9])
# consistency of milk_to_eef_pos
def consist(obs, name):
    mp = obs[:, :-1, F['milk_pos']]; ep = obs[:, :-1, F['eef_pos']]; q = obs[:, :-1, F['eef_quat']]
    rel = obs[:, 1:, F['milk_to_eef_pos']]
    R = Rot.from_quat(q.reshape(-1, 4))
    pred = R.inv().apply((mp - ep).reshape(-1, 3)).reshape(rel.shape)
    err = pred - rel
    print(name, 'milk_to_eef consistency: mean err', err.reshape(-1, 3).mean(0), 'max abs', np.abs(err).max())
    R2 = Rot.from_quat(obs[:, :-1, F['eef_quat_site']].reshape(-1, 4))
    pred2 = R2.inv().apply((mp - ep).reshape(-1, 3)).reshape(rel.shape)
    print('   with eef_quat_site: mean err', (pred2 - rel).reshape(-1, 3).mean(0), 'max abs', np.abs(pred2 - rel).max())
consist(obs_tr, 'train'); consist(obs_tg, 'target')
# grasp statistics
ph_tr, ph_tg = tr['phases'], tg['phases']
def grasp_stats(obs, ph, name):
    g = ph[:, :, 1]
    o = obs[:, 1:][g[:, :-1]]  # obs after step where grasp holds
    print(name, 'n grasp steps', len(o))
    print('  gripper_qpos mean', o[:, 60:62].mean(0), 'std', o[:, 60:62].std(0))
    print('  milk_to_eef_pos (lagged) mean', o[:, 0:3].mean(0), 'std', o[:, 0:3].std(0))
    print('  eef z - milk z mean', (o[:, 51] - o[:, 9]).mean(), 'std', (o[:, 51] - o[:, 9]).std())
grasp_stats(obs_tr, ph_tr, 'train'); grasp_stats(obs_tg, ph_tg, 'target')
print('gripper qpos range train', obs_tr[:, :, 60].min(), obs_tr[:, :, 60].max(), obs_tr[:, :, 61].min(), obs_tr[:, :, 61].max())
print('gripper qpos range target', obs_tg[:, :, 60].min(), obs_tg[:, :, 60].max(), obs_tg[:, :, 61].min(), obs_tg[:, :, 61].max())
```