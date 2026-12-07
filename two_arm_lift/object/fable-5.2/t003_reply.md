HYPOTHESIS: The pot itself is different in the target environment: its handles sit about 2.8 cm higher (and the pot centre about 1.4 cm higher, possibly with handles slightly farther apart), so the policy's learned reach/grasp set points for the handle height are off, and robot0 in particular misses its handle.

The kernel was restarted, so I need to reload the data first. The last result showed that at step 0 all robot observations are identical for matched seeds, but pot_pos z differs by 0.014 m and the handle positions by up to 0.028 m, with handle z shifted by +0.028 m on average and handle y shifted outward by about 0.012 m. That is a geometry change of the object, not of the robots. I will now reload everything, write the first notes, and measure the pot geometry exactly in both environments: the handle offsets in the pot's own frame (using pot_quat), the pot centre height on the table, and the handle spacing. If the handle offset in the pot frame is constant within each environment and differs between them, the geometry-shift hypothesis is confirmed and I will know its exact size.

```python
import numpy as np, pandas as pd, os
np.set_printoptions(precision=4, suppress=True, linewidth=200)

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
obs_tr, act_tr = tr['obs'], tr['actions']
obs_tg, act_tg = tg['obs'], tg['actions']
seeds_tg = tg['seed'].astype(int); seeds_tr = tr['seed'].astype(int)
idx = [int(np.where(seeds_tr == s)[0][0]) for s in seeds_tg]
F = dict(OBS_FIELDS)
PN = [str(n) for n in tg['phase_names']]

def quat_to_mat(q):  # q = (x, y, z, w), batched
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], -1),
                  np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], -1),
                  np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1)], -2)
    return R

def handle_local(obs):
    R = quat_to_mat(obs[..., F['pot_quat']])
    p = obs[..., F['pot_pos']]
    h0 = np.einsum('...ji,...j->...i', R, obs[..., F['handle0_xpos']] - p)
    h1 = np.einsum('...ji,...j->...i', R, obs[..., F['handle1_xpos']] - p)
    return h0, h1

for name, o in [('train', obs_tr), ('target', obs_tg)]:
    h0, h1 = handle_local(o)
    print(name)
    print('  handle0 in pot frame: mean', h0.reshape(-1, 3).mean(0), 'std', h0.reshape(-1, 3).std(0))
    print('  handle1 in pot frame: mean', h1.reshape(-1, 3).mean(0), 'std', h1.reshape(-1, 3).std(0))
    print('  pot z at t=0: mean', o[:, 0, 2].mean(), 'min', o[:, 0, 2].min(), 'max', o[:, 0, 2].max())
    print('  handle0 z at t=0:', o[:, 0, 9].mean(), ' handle1 z at t=0:', o[:, 0, 12].mean())
    print('  handle spacing:', np.linalg.norm(o[:, 0, 7:10] - o[:, 0, 10:13], axis=-1).mean())
    print('  pot xy at t=0 range:', o[:, 0, :2].min(0), o[:, 0, :2].max(0))

print('\nmatched t=0 diffs (target - train):')
print(' pot_pos', (obs_tg[:, 0, 0:3] - obs_tr[idx, 0, 0:3]).mean(0))
print(' handle0', (obs_tg[:, 0, 7:10] - obs_tr[idx, 0, 7:10]).mean(0), ' absmax', np.abs(obs_tg[:, 0, 7:10] - obs_tr[idx, 0, 7:10]).max(0))
print(' handle1', (obs_tg[:, 0, 10:13] - obs_tr[idx, 0, 10:13]).mean(0), ' absmax', np.abs(obs_tg[:, 0, 10:13] - obs_tr[idx, 0, 10:13]).max(0))

notes = """# NOTES (kept across restarts)
## Run 1-3 findings
- Data: train 100 eps (85% success at last step), target 20 eps (10 succ / 10 fail, selected).
- Target failures: grasp0 never reached in 9/10 failures; grasp1 reached in 5/10. Robot0 side is where it breaks.
- At t=0 robot obs identical for matched seeds; pot_pos z differs +0.014 m, handle z +0.028 m, handle y outward ~0.012
  => object GEOMETRY differs in target (handles higher). Exact geometry measured in run 3 (see below).
"""
os.makedirs('/work', exist_ok=True)
open('/work/notes.md', 'w').write(notes)
print('notes written')
```