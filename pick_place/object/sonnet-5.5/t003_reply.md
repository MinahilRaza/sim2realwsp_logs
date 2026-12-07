HYPOTHESIS: unknown (candidates: slower or weaker arm tracking, an observation offset such as a shifted eef or milk position, or changed gripper behaviour)

Target episodes that succeed hit every phase about 10-20 steps later than their training twins. Target episodes also nearly always enter "reach" (grip site within 5 cm of the carton centre), which happens in only 37% of training episodes, so the hand ends up somewhere different relative to the carton. Failures mostly never grasp, or grasp only very late. Next I'll compare low-level dynamics: how far each joint moves per step relative to the commanded 0.05*a, the gripper finger response to a[7], and whether the first observations from identical initial states differ (which would expose an observation offset). If the joint response is uniformly smaller, that points to a dynamics change; if the step-0 observations differ, it is an observation change.

```python
O = OBS_FIELDS
otr = tr['obs']; atr = tr['actions']; otg = tg['obs']; atg = tg['actions']
# step-0 observation comparison for matched seeds
d0 = otg[:,0,:] - otr[seeds,0,:]
for k,sl in O.items():
    print(k, np.round(np.abs(d0[:,sl]).max(),5))
```