HYPOTHESIS: unknown

The target failures stall early: most of the 10 failed episodes never grasp, or grasp very late (step 222-304), and none reaches carry. The successes look only slightly slower than typical training timings. Next I'll read edit_rules.json and set the target episodes beside the training episodes with the same seeds. I'll compare phase timings and the early trajectories (step 0-60) of eef_pos, joint_pos and actions. If the hand moves differently under the same actions from the same initial state, the dynamics differ, for example in actuation gain or arm mass. If the motion is the same but the carton behaves differently, the carton's physics differ.

```python
print(open('/data/edit_rules.json').read())
trl = lab[lab.file.str.contains('train')].set_index('seed')
tgl = lab[lab.file.str.contains('target')].set_index('seed')
cmp = tgl[['label','episode_return','reach','grasp','lift','carry','place']].join(trl[['label','episode_return','reach','grasp','lift','carry','place']], rsuffix='_tr')
print(cmp.to_string())
print('train success rate', tr['success'].mean())
```