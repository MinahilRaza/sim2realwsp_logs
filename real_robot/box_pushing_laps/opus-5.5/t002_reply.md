HYPOTHESIS: unknown. The column guide is read but no data has been compared yet.

The guide shows the robot logs record every stage of the command path: act_vel, cmd_vel with the controller's velocity limit, the arm-control network, the smoothed targets, what is sent to the SDK, and the measured state. The terminal logs hold warnings and operator inputs. Next I'll read rollout_labels.csv and edit_rules.json, and compare per-rollout success, laps and time between target and training for the matched rollouts 0-15. If target laps or times are much larger than in training for the same starts and goals, the problem is efficiency (wandering, slow progress), not plain failure.

```python
import pandas as pd, json
lab = pd.read_csv('/data/rollout_labels.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(lab.columns.tolist())
print(lab[lab.file.str.contains('target')].to_string())
print(lab[lab.file.str.contains('train')].head(16).to_string())
print(json.load(open('/data/edit_rules.json')))
```