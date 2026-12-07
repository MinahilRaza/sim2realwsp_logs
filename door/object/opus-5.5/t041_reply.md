HYPOTHESIS: unknown. My notes are empty, so the earlier findings are lost, though run 40 suggests I was looking at how gripper finger position feeds into the arm actions.

The last output showed one thing. Shifting the finger-position input changes the arm actions for joints 4-6 about as much as their natural variation does. That is a lead, but I don't know what it rests on. Since nothing was recorded, I will rebuild the basic comparison between the training and target environments in one pass. That covers success rates, how far the door and handle get, initial observations that should match across paired episodes, gripper behaviour, and joint tracking. I will then write the results to /work/notes.md straight away. If the target difference shows up mainly in one channel, that will point to the cause; examples are a different gripper response, handle stiffness, door friction, or the action-to-motion gain.

```python
import numpy as np, pandas as pd, os, json
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
F = OBS_FIELDS
def S(n): return F[n]
otr, atr = tr['obs'], tr['actions']; otg, atg = tg['obs'], tg['actions']
print('success train', tr['success'].mean(), 'target', tg['success'].mean())
print('return train mean', tr['episode_return'].mean().round(1), 'target', tg['episode_return'].round(1))
# matched first 20
m = slice(0,20)
d0 = np.abs(otr[m,0]-otg[:,0]).max(0)
print('max |obs0 diff| matched by field:', {k: float(d0[v].max().round(5)) for k,v in F.items()})
hq = S('handle_qpos'); hg = S('hinge_qpos'); gq = S('gripper_qpos')
for name, o in [('train20', otr[m]), ('target', otg)]:
    print(name, 'max handle_qpos', np.abs(o[:,:,hq]).max(1).ravel().round(2))
    print(name, 'max hinge', o[:,:,hg].max(1).ravel().round(2))
    d = np.linalg.norm(o[:,:,S('handle_to_eef_pos')],axis=-1)
    print(name, 'min dist to handle', d.min(1).round(3))
```