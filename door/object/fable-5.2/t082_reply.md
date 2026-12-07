HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 81 showed the kernel state survived the restart and that `/work/edited` is identical to `/work/best_1` (the V4 edit). Input clipping occurs in only 0.05% of training states and 0.8% of target states, and only in joint velocity, joint acceleration and gripper velocity. The edit neither reads nor writes those inputs, so the "original policy on a virtual observation" equivalence is not affected. The edit changes actions strongly on recorded states, as intended, because recorded states have the hand 45 mm too far out along the lever.

One weak point remains from my notes: in the turn phase the self-consistent shift is only about -38 mm instead of -45 mm, so the predicted finger overlap behind the lever is smaller than in training. Target failures happen exactly in the late turn (stall at 0.75-1.08 rad), so I want the predicted overlap as a function of handle angle, not only in the early turn. To do that I first need to recall which helper functions I defined, so this run lists my callables and main arrays. If the late-turn overlap turns out comfortably positive, V4 stands; if it approaches zero for some episodes, I will add a turn-phase correction.

```python
import types, inspect
funcs = []
arrs = []
for k in sorted(globals().keys()):
    if k.startswith('_'):
        continue
    v = globals()[k]
    if isinstance(v, types.FunctionType) and getattr(v, '__module__', '') == '__main__':
        try:
            sig = str(inspect.signature(v))
        except Exception:
            sig = '(?)'
        funcs.append(k + sig)
    elif isinstance(v, np.ndarray) and v.size <= 5000000:
        arrs.append(f'{k}{list(v.shape)}')
    elif isinstance(v, (float, int)) and not isinstance(v, bool):
        arrs.append(f'{k}={v:.5g}' if isinstance(v, float) else f'{k}={v}')
print('FUNCTIONS (%d):' % len(funcs))
print('\n'.join(funcs)[:5200])
print('ARRAYS/SCALARS (%d):' % len(arrs))
print(' '.join(arrs)[:4300])
```