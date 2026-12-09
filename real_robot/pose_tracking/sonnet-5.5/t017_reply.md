HYPOTHESIS: The real arm's extra lag (a 0.2 s cubic trajectory restarted by each 10 Hz command, plus about 20 ms dead time) turns the policy's strong velocity feedback into excitation at about 4 Hz.

The data model of the real arm fits very well in free-running replay of the logged commands: dead time 18 ms, extra lag 7 ms and cubic duration 0.196 s explain joint velocity with R² mostly 0.8-0.99 and position within 2-10 mrad over whole rollouts. The one weak case is sh1 on goal 1, where that joint barely moves. So the real command path is now characterised from data rather than assumed. Next I will read the training environment's reference generator and delay code, so that I can reproduce the training command path just as faithfully and compare both loops on equal terms.

```python
src = open('/data/train_env_code/action_and_observation_terms.py').read()
import re
idx = [m.start() for m in re.finditer(r'^(class |def )', src, re.M)]
for i in idx:
    print(src[i:src.index('\n',i)])
a = src.find('class ArmJointTargetAction(')
print(src[a:a+9000])
```