HYPOTHESIS: The target controller caps the base velocity command at ±0.15 m/s and ±0.15 rad/s, half of the ±0.3 range the policy was trained with. The policy walks and turns at half speed, its pushes and corrections lag, and episodes overrun 60 s. This is still unconfirmed and there may be other causes.

The terminal log shows vel_cmd values saturating at exactly ±0.15 in all three components, while act_vel = 0.3·clip(a) can reach ±0.3. The box's summed path length (28.9 m for a 0.38 m displacement) is also suspicious: it could be mocap jitter or real box shaking. For long stretches the robot circles around a stationary box near the goal instead of pushing it. Next I will scan all terminal logs for non-routine lines (warnings, operator inputs, limits) and compare act_vel with cmd_vel and sdk_sent_vel in one control_debug file. That will quantify the velocity limit and any other differences in the command path. If cmd_vel = clip(act_vel, ±0.15) everywhere, the limit hypothesis is supported; other warnings could point to additional causes.

```python
import glob, re, collections
logs = sorted(glob.glob('/data/robot_logs/terminal_*.log'))
cnt = collections.Counter()
examples = {}
for f in logs:
    for l in open(f):
        body = l.split('|',1)[1].strip() if '|' in l else l.strip()
        tag = body.split(']')[0]+']' if body.startswith('[') else body[:20]
        if tag in ('[push]',): continue
        key = re.sub(r'[-+]?\d+\.?\d*', '#', body)[:90]
        cnt[key]+=1
        examples.setdefault(key, (os.path.basename(f)[9:35], body[:200]))
for k,v in cnt.most_common(80):
    print(v, examples[k])
```