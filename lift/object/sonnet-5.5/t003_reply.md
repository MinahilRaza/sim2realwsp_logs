HYPOTHESIS: the policy picks the cube up at the usual time in the target environment, but then fails to keep it. It drops or loses the cube after lifting, for example because of lower friction, a heavier cube or a weaker grip.

The first-lift time is about the same in both environments (about 100 steps), but the fraction of steps with the cube lifted is much lower in several target episodes (ep 1: 0.34, ep 10: 0.16, ep 3: 0.54). Ep 2 never lifts at all. So the problem looks like holding the cube, not reaching or grasping. I'll look at the time course of cube height, gripper opening, the gripper command and the gripper-to-cube offset in these episodes, compared with the matched training episodes.

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
def show(ep, steps):
    print(f'--- episode {ep}')
    for t in steps:
        print(t, 'TR cz %.3f g2c %s gq %s ga %.2f | TG cz %.3f g2c %s gq %s ga %.2f' % (
            o_tr[ep,t,2], o_tr[ep,t,7:10], o_tr[ep,t,56:58], a_tr[ep,t,7],
            o_tg[ep,t,2], o_tg[ep,t,7:10], o_tg[ep,t,56:58], a_tg[ep,t,7]))
for ep in [1, 2, 10]:
    show(ep, [0,20,40,60,80,100,120,150,200,300,400,499])
```