HYPOTHESIS: unknown

Nothing has been examined yet, so I will start with the data documentation and the file layout. I want to know which columns are policy inputs and outputs, which describe the environment, and what the robot logs, robot code and training code contain. Then I can compare the command and observation paths of the two environments.

```python
import os, subprocess
for root, dirs, files in os.walk('/data'):
    for f in files:
        p = os.path.join(root, f)
        print(p, os.path.getsize(p))
print(open('/data/COLUMNS.md').read())
print(os.listdir('/work'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read())
```