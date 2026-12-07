HYPOTHESIS: unknown

Target success is 16/20 (vs 19/20 for the matched training episodes), and even successful target episodes have returns ~380 vs ~415, so lifting happens later or is less stable. Next I compare matched episodes step by step: time of first lift, cube z trajectory, eef z, gripper state, and the per-step observation differences at step 0 (which tells whether the initial observation itself differs) and over the approach phase (which tells whether the dynamics differ, e.g. commanded joint targets not being reached). A clear difference between commanded joint deltas and realised joint motion would point at a dynamics change; a difference in cube_pos vs eef geometry would point at a perception/kinematics offset.

```python
def first_true(a):
    idx = np.where(a)[0]
    return idx[0] if len(idx) else -1
for i in range(20):
    print(i, 'train first lift', first_true(tr['is_success'][i]), 'frac lifted', tr['is_success'][i].mean().round(2),
          '| target first lift', first_true(tg['is_success'][i]), 'frac lifted', tg['is_success'][i].mean().round(2))
# initial observation difference
d0 = tg['obs'][:,0,:] - tr['obs'][:20,0,:]
print('max abs initial obs diff per field:')
for k,s in OBS_FIELDS.items():
    print(k, np.abs(d0[:,s]).max().round(5))
```