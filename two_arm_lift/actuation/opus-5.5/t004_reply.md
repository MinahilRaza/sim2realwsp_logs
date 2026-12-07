HYPOTHESIS: something about robot0 alone changed in the target environment (its dynamics or how its actions are mapped to joints). After the identical first action, only robot0's state differs at step 1, while robot1's is bit-identical.

Step-0 observations and actions match exactly between matched seeds, and the recorded joint velocities agree with the finite-difference velocities in both environments (corr ≥ 0.98). So the observations are not corrupted; the physics differs. Crucially, after the same step-0 action, robot0's joints already differ at step 1 (up to 2.8e-4 rad, velocity up to 0.015 rad/s), while robot1 and the pot are identical. Robot1's larger motion later is probably a downstream effect of different states and actions. Next I will measure, per robot0 joint, the step-1 difference relative to the commanded action, to see whether it looks like a gain change (scaled response), a sign flip, or an offset on a joint. I will also check when robot1 first diverges. A per-joint ratio pattern such as a uniform scale, or a single wrong joint, would point to the specific mechanism.

```python
np.set_printoptions(suppress=True, linewidth=200)
q0tr = tr['obs'][:20,:,19:26]; q0tg = tg['obs'][:,:,19:26]
a0 = tg['actions'][:,0,0:7]
dtr = q0tr[:,1]-q0tr[:,0]; dtg = q0tg[:,1]-q0tg[:,0]
print('action step0 robot0 (ep0-4):\n', a0[:5])
print('dq train step1:\n', dtr[:5]); print('dq target step1:\n', dtg[:5])
print('ratio target/train (median over eps):', np.round(np.median(dtg/dtr,0),3))
print('vel train', tr['obs'][:5,1,40:47]); print('vel target', tg['obs'][:5,1,40:47])
# first divergence step for robot1 state
for e in range(5):
    dd = np.abs(tr['obs'][e,:,69:76]-tg['obs'][e,:,69:76]).max(1)
    print('ep',e,'robot1 first diverge step', np.argmax(dd>0), 'robot0 action diverge step', np.argmax(np.abs(tr['actions'][e]-tg['actions'][e]).max(1)>0))
```