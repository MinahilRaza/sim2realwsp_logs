HYPOTHESIS: failures in both environments come from closing the gripper while the eef is still too high, and the target's contact physics turns more of those marginal closes into failures.

The crash happened again, and now on a plain 11 MB allocation inside `np.array(tr['obs'])`. That means the kernel is close to its memory limit, probably because of big arrays left over from earlier blocks, not because of the data itself. I'll list the largest variables, delete the ones I don't need, and check how much memory the process uses before reloading anything. I'll write the notes first, since the previous attempt failed before saving them.

```python
import gc, sys, os
notes = """# NOTES (written after run 53)
## Findings
- Target vs train: matched episodes (same initial state) are identical to ~1e-4 sigma until first contact (steps ~80-100),
  then diverge abruptly (joint_acc jump ~1 sigma at the contact step). => target differs only in contact physics
  (cube/finger friction, mass or stiffness), not in arm dynamics, observations or action mapping.
- Success: train 91/100 (matched 19/20), target 17/20. Return: train 395 (matched 402), target 356.
- 'Clean grasp' (first lift within 25 steps of close onset): train 96/100, target 16/20. Bad grasps in both envs start with the
  eef too high at close onset: gz(cube-eef z) = -1.9cm (target bad) / -2.55cm (train bad, n=4) vs -0.4cm for clean ones.
  gy ~ +1cm lateral offset also correlates with bad grasps.
- Policy is very sensitive to joint_acc and joint_vel (zeroing joint_acc: mean|da7|=0.27, arm 0.21).
- Hold phase: a7 mean 0.56, std 0.55 (jittery) in train; gripper squeeze force ~ proportional to a7.
- Failures in target: ep6 (high grasp, stuck gz=-1.1cm, never lifts), ep15 (fingers close fully w/o cube, a7 stays 0.5 -> never reopens),
  ep16 (tilted-cube pinch), eps 0/8 (drops), 18 (late regrasp).
## Edits: none yet
"""
open('/work/notes.md','w').write(notes)
sizes=[]
for k,v in list(globals().items()):
    if isinstance(v, np.ndarray): sizes.append((v.nbytes/1e6, k, v.shape))
sizes.sort(reverse=True); print(sizes[:12])
try:
    import resource; print('maxrss MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
except Exception as ex: print(ex)
try:
    with open('/proc/self/status') as f:
        print([l.strip() for l in f if l.startswith(('VmRSS','VmSize','VmPeak'))])
    with open('/proc/meminfo') as f:
        print([l.strip() for l in f if l.startswith(('MemTotal','MemAvailable'))])
except Exception as ex: print(ex)
```