HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

Run 40 showed that the height-neutral phase direction `d_n` at strength x1.0 gives the best predicted clean-touchdown share in the target (r0 0.86, r1 0.79, both 0.65) while keeping the training approach intact (0.71 / 0.92). Strengths x0.85 and x1.15 are both clearly worse, so the window is narrow and I should treat x1.0 as fragile rather than as a tuned optimum. Because the conversation was restarted, I first need to know whether the kernel still holds my tools (FK, free-space predictor, touchdown yardstick, `d_n`, gamma) or whether I must rebuild them. This run only inspects the kernel state and the edit folder; it does not change anything. If the variables are present I proceed directly to component B (what the hold-height regulation reads) and to saving component A; if not, I rebuild the tools from the notes.

```python
import os, numpy as np
g = globals()
want = ['panda_fk','fk_eef','jac_pos','ik_shift','free_rollout','touchdown','RESP','GRIP','d_n','d_c2','gamma',
        'tr','tg','W','mref','NAMES','SHAPES','OBS_FIELDS','NORM']
print({k: (k in g) for k in want})
user_vars = sorted(k for k,v in g.items() if not k.startswith('_') and not isinstance(v, type(os)))
print(len(user_vars), user_vars)
print('edited:', edited(), os.listdir('/work'), os.listdir('/work/edited'))
```