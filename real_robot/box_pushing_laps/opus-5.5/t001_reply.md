HYPOTHESIS: unknown. I have not looked at the data yet.

I'll start by reading /data/COLUMNS.md, any existing /work/notes.md, and the file listing of /data and /data/robot_logs. That shows which signals exist for comparing the target environment with training. Nothing is tested in this step; it is orientation only. Once I know the column layout I can compare the command path and the robot response between the two environments.

```python
import os, numpy as np
print(open('/data/COLUMNS.md').read())
print('----')
print(os.listdir('/data'))
print(sorted(os.listdir('/data/robot_logs'))[:50])
print(os.path.exists('/work/notes.md') and open('/work/notes.md').read())
```