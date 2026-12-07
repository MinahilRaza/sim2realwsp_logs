HYPOTHESIS: unknown – the earlier context was closed without notes, so I am treating the cause as not yet established; the last run only shows that some episodes end in "frozen" states with a tilted cube, in both environments.

The last result shows that scaling the cube-tilt reading (quaternion x, y) releases the frozen states but barely changes actions in normal states. That is a possible handle on a symptom, not a diagnosis of what differs in the target environment. My notebook is empty, so I first need to rebuild the basic picture compactly and write it down. I will compare the 20 matched episode pairs: success rates, returns, when the grasp and lift happen, and how joint motion responds to the same commands in each environment. If the target differs in dynamics (for example cube mass, friction, or controller gain), the response of joint motion to action, or the cube's behaviour once grasped, should differ systematically across matched pairs. If instead nothing differs before the failure point, the difference is in the observations or the cube itself.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=3, suppress=True, linewidth=200)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
To, Ta, Tr_, Ts = tr['obs'], tr['actions'], tr['rewards'], tr['is_success']
Go, Ga, Gr, Gs = tg['obs'], tg['actions'], tg['rewards'], tg['is_success']
print('train success', tr['success'].mean(), 'n', len(tr['success']), '| first 20:', tr['success'][:20].mean())
print('target success', tg['success'].mean(), 'n', len(tg['success']))
print('train return mean', tr['episode_return'].mean(), 'first20', tr['episode_return'][:20].mean(), '| target', tg['episode_return'].mean())

def first_true(m):
    return int(np.argmax(m)) if m.any() else -1

rows = []
for i in range(20):
    r = {}
    for nm, O, A, S, R in (('tr', To, Ta, Ts, Tr_), ('tg', Go, Ga, Gs, Gr)):
        z = O[i, :, 2]
        d = np.linalg.norm(O[i, :, 7:10], axis=1)
        r[nm + '_succ'] = int(S[i, -1])
        r[nm + '_ret'] = round(float(R[i].sum()), 1)
        r[nm + '_tlift'] = first_true(S[i] > 0)
        r[nm + '_nlift'] = int((S[i] > 0).sum())
        r[nm + '_zmax'] = round(float(z.max()), 3)
        r[nm + '_zend'] = round(float(z[-1]), 3)
        r[nm + '_dmin'] = round(float(d.min()) * 1000, 1)
        r[nm + '_tclose'] = first_true(A[i, :, 7] > 0)
        r[nm + '_gq_end'] = round(float(O[i, -1, 56] - O[i, -1, 57]) * 1000, 1)
    rows.append(r)
df = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(df.to_string())

# initial state check: are matched episodes identical at t=0?
print('max |obs0 diff| per field between matched episodes:')
for k, sl in OBS_FIELDS.items():
    print(f'  {k:22s} {np.abs(To[:20, 0, sl] - Go[:, 0, sl]).max():.5f}')
```