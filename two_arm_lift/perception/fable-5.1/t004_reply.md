HYPOTHESIS: unknown (the pot's initial position differs: shifted by ~+1 cm in world x with small scatter, while both robots start identically)

At step 0 only the pot-related fields differ: pot_pos and both handles are shifted by the same vector (mean +1.0 cm in x, ~0 in y/z, std ~3 mm), with identical pot quaternion and identical robot states. This looks like either a changed object placement or a pot that moved/settled differently before the first observation (the scatter in z is suspicious since a resting pot should have a fixed z). I will now check the training-set spread of pot z at step 0, whether the x/y shift correlates with the pot's yaw (body-frame vs world-frame shift), and how pot_pos evolves over the first 30 steps in target vs training before any contact (drift would indicate sliding/tilted table/external force; a constant offset would indicate a placement or geometry change).

```python
def yaw_from_quat(q):
    x,y,z,w = q
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
yaws = np.array([yaw_from_quat(tr['obs'][s][0,3:7]) for s in seeds])
print('yaw deg', np.degrees(yaws).round(1))
print('dx', D[:,0].round(4)); print('dy', D[:,1].round(4)); print('dz', D[:,2].round(4))
print('corr dx-cos(yaw)', np.corrcoef(D[:,0], np.cos(yaws))[0,1], ' corr dy-sin(yaw)', np.corrcoef(D[:,1], np.sin(yaws))[0,1])
print('train pot z at step0: mean %.4f std %.5f' % (tr['obs'][:,0,2].mean(), tr['obs'][:,0,2].std()))
print('target pot z at step0:', tg['obs'][:,0,2].round(4))
print('train pot z step0 for these seeds', tr['obs'][seeds,0,2].round(4))
# pot pos evolution over first 40 steps (every 5), episode seed 5 (target failure)
k=5; s=seeds[k]
for t in range(0,41,5):
    print(t, 'train', tr['obs'][s][t,0:3].round(4), 'target', tg['obs'][k][t,0:3].round(4), ' grip0toh0 tr', tr['obs'][s][t,13:16].round(3), 'tg', tg['obs'][k][t,13:16].round(3))
```