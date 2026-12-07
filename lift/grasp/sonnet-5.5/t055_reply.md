HYPOTHESIS: failures in both environments come from closing while the eef is too high, and the target's contact physics turns more of those marginal closes into failures.

The process is using 12 GB of the 16 GB limit, although the arrays I can see add up to only about 300 MB. So the memory is held by freed-but-unreturned allocations from my loops over the lazy NpzFile, which re-read 12 MB on every access. I'll delete the big leftovers and call gc, check whether RSS drops, and then load the data once into plain arrays. If RSS stays high I'll work within the roughly 4 GB that remains.

```python
for k in ['h1a','h0a','x_all','x2','pre1_s','pre0_s','h1_s','h0_s','allobs_tr','Otr_all','O_all','ot','og','base','a2','dx','win','xw']:
    if k in globals(): del globals()[k]
gc.collect()
try:
    import ctypes; ctypes.CDLL('libc.so.6').malloc_trim(0)
except Exception as ex: print('trim n/a', ex)
with open('/proc/self/status') as f:
    print([l.strip() for l in f if l.startswith('VmRSS')])
# load data once into plain arrays
with np.load('/data/train_rollouts.npz', allow_pickle=True) as z:
    TR_O = z['obs'].copy(); TR_A = z['actions'].copy(); TR_S = z['success'].copy(); TR_R = z['episode_return'].copy(); TR_IS = z['is_success'].copy()
with np.load('/data/target_rollouts.npz', allow_pickle=True) as z:
    TG_O = z['obs'].copy(); TG_A = z['actions'].copy(); TG_S = z['success'].copy(); TG_R = z['episode_return'].copy(); TG_IS = z['is_success'].copy()
tr = None; tg = None; gc.collect()
with open('/proc/self/status') as f:
    print([l.strip() for l in f if l.startswith('VmRSS')])
print(TR_O.shape, TG_O.shape, TR_S.mean(), TG_S.mean())
open('/work/notes.md','w').write("""# NOTES (after run 54)
## Findings
- Target vs train: matched episodes (same initial state) are identical to ~1e-4 sigma until first contact (steps ~80-100),
  then diverge abruptly (joint_acc jump ~1 sigma at the contact step). => target differs only in contact physics
  (cube/finger friction, mass or stiffness), not in arm dynamics, observations or action mapping.
- Success: train 91/100 (matched 19/20), target 17/20. Return: train 395 (matched 402), target 356.
- Clean grasp (first lift within 25 steps of close onset): train 96/100, target 16/20. Bad grasps in both envs start with eef too high at
  close onset: gz(cube-eef z) = -1.9cm (target bad) / -2.55cm (train bad, n=4) vs -0.4cm clean. gy ~ +1cm offset also correlates.
- Policy very sensitive to joint_acc/joint_vel (zeroing joint_acc: mean|da7|=0.27, arm 0.21).
- Hold phase: a7 mean 0.56, std 0.55 (jittery) in train; gripper squeeze force ~ prop. to a7.
- Target failures: ep6 (high grasp, stuck gz=-1.1cm, never lifts), ep15 (fingers close w/o cube, a7 stays 0.5, never reopens),
  ep16 (tilted cube pinch), eps 0/8 (drops), 18 (late regrasp).
- MEMORY: never index npz lazily inside loops (kernel went to 12GB). Data now in TR_O/TR_A/TG_O/TG_A etc.
## Edits: none yet
""")
```