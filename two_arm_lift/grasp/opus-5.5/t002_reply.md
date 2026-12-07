HYPOTHESIS: unknown

Several target failures do reach success at some point: seeds 11, 56, 68, 72, 73 and 79 reach success between steps 75 and 185 but are not successful at the end. So in those episodes the pot is lifted and then dropped or lowered. Other failures (seeds 14, 28, 53, 65) are stuck earlier, at grasp or lift. Next I will read edit_rules.json and compare each target episode with its training twin. I will look at return, phase timing and final success, plus the pot height and tilt over time, to see whether failures are drops after the lift or problems in the grasp.

```python
import json
print(open('/data/edit_rules.json').read()[:3000])
trl = lab[lab.file.str.contains('train')].set_index('seed')
tgl = lab[lab.file.str.contains('target')].set_index('seed')
cmp = tgl[['label','episode_return','reach0','reach1','grasp0','grasp1','lift','success']].join(trl[['label','episode_return','reach0','reach1','grasp0','grasp1','lift','success']], rsuffix='_tr')
print(cmp.to_string())
print('train success rate', tr['success'].mean(), 'mean return', tr['episode_return'].mean())
```