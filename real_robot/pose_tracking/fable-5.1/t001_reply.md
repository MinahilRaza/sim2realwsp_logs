HYPOTHESIS: unknown

I am starting fresh (or resuming), so my first step is to check whether /work/notes.md exists from an earlier part of this session, then read /data/COLUMNS.md and the layout of the data folders. This tells me what the recorded columns mean and what code ran on the robot, which I need before comparing training and target rollouts. The outcome that would guide the diagnosis is a concrete description of the command path on the robot versus in the training environment (timing, delay, filter, mapping) and how the fingertip trajectories differ in the target rollouts.

```python
import os, numpy as np, textwrap
print("notes exists:", os.path.exists('/work/notes.md'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read()[:20000])
print("edited:", edited())
for root in ['/data', '/data/robot_logs', '/data/robot_code', '/data/robot_checks', '/data/train_env_code']:
    print("\n==", root)
    for f in sorted(os.listdir(root)):
        p = os.path.join(root, f)
        print(f, os.path.getsize(p) if os.path.isfile(p) else '<dir>')
print("\n==== COLUMNS.md ====")
print(open('/data/COLUMNS.md').read())
```