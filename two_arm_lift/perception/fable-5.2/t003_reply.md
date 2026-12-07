HYPOTHESIS: The arms respond identically in free space in both environments, so the difference is in the pot itself (its t=0 position already differs by up to 1.6 cm between matched episodes), e.g. changed pot geometry, mass or friction that makes robot0's grasp fail; the exact property is still unknown.

The kernel was restarted, so I need to reload the data. Run 2 showed that free-space joint response (first 15 steps) is identical per joint in both environments for both robots, and all robot observations at t=0 match exactly, which rules out arm actuation or arm-sensing changes. The only t=0 difference is in pot_pos / handle positions (up to 0.016 m) while pot_quat matches, so the pot's geometry or resting pose differs. Now I will look at which component of pot_pos differs at t=0 (z would suggest a different pot size or body height; x/y an offset), the handle-to-pot-centre geometry in both environments (handle spacing and height), and how the pot moves during contact (how far it is pushed before grasp, lift heights, slips), which would reveal mass or friction changes. I will also start the notes file.

```python
import numpy as np, pandas as pd, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
obs_tr, act_tr = tr['obs'], tr['actions']
obs_tg, act_tg = tg['obs'], tg['actions']
F = OBS_FIELDS
def sl(name): return F[name]
phase_names = [str(p) for p in tr['phase_names']]
tr_seed = tr['seed'].astype(int); tg_seed = tg['seed'].astype(int)
jm = [int(np.where(tr_seed == s)[0][0]) for s in tg_seed]
succ_tg = tg['success'].astype(bool)

notes = """# Notes (WSP TwoArmLift repair)
## Run 1-2 findings
- Target (20 selected eps): 10 succ / 10 fail. Train 85/100 success at last step.
- Matched comparison: reach phases at same steps; grasp0 NEVER reached in target seeds 5,7,11,37,43 (robot0 side fails);
  grasp1 ~unchanged. grasp0 share of steps: train 0.50, target-succ 0.55, target-fail 0.15.
- Free-space joint response (first 15 steps) identical per joint in both envs, both robots -> arm actuation NOT changed.
- All robot obs identical at t=0; only pot_pos/handle pos differ at t=0 (up to 0.016 m), pot_quat identical -> pot differs.
"""
open('/work/notes.md', 'w').write(notes)

# which component of pot_pos differs at t=0
d = obs_tg[:, 0, :] - obs_tr[jm][:, 0, :]
print('pot_pos diff t=0 (target - train), per episode:\n', np.round(d[:, sl('pot_pos')], 4))
print('handle0 diff t=0:\n', np.round(d[:, sl('handle0_xpos')], 4)[:5])
print('handle1 diff t=0:\n', np.round(d[:, sl('handle1_xpos')], 4)[:5])

# geometry: handle positions relative to pot centre, in pot frame
def quat_to_mat(q):  # (x,y,z,w)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1-2*(y*y+z*z); R[..., 0, 1] = 2*(x*y-z*w); R[..., 0, 2] = 2*(x*z+y*w)
    R[..., 1, 0] = 2*(x*y+z*w); R[..., 1, 1] = 1-2*(x*x+z*z); R[..., 1, 2] = 2*(y*z-x*w)
    R[..., 2, 0] = 2*(x*z-y*w); R[..., 2, 1] = 2*(y*z+x*w); R[..., 2, 2] = 1-2*(x*x+y*y)
    return R
for name, obs in (('train', obs_tr), ('target', obs_tg)):
    R = quat_to_mat(obs[:, :, sl('pot_quat')].astype(np.float64))
    p = obs[:, :, sl('pot_pos')].astype(np.float64)
    for h in (0, 1):
        hp = obs[:, :, sl(f'handle{h}_xpos')].astype(np.float64) - p
        loc = np.einsum('etji,etj->eti', R, hp)   # R^T * hp
        print(f'{name}: handle{h} in pot frame mean {np.round(loc.mean((0,1)), 4)} std {np.round(loc.std((0,1)), 5)}')
    print(f'{name}: pot z at t=0: mean {p[:,0,2].mean():.4f} min {p[:,0,2].min():.4f} max {p[:,0,2].max():.4f};  pot xy t=0 range x[{p[:,0,0].min():.3f},{p[:,0,0].max():.3f}] y[{p[:,0,1].min():.3f},{p[:,0,1].max():.3f}]')
    print(f'{name}: pot z after settle (t=5): mean {p[:,5,2].mean():.4f}')
```