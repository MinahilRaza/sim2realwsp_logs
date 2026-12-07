HYPOTHESIS: Re-opening the fingers after the gz < -3 cm state does lead to successful regrasps, because the recorded episodes that recovered on their own passed through exactly that sequence.

Run 107 shows the threshold choice is not tuned: at -3.0 cm all 9 training failures and 2 of 3 target failures have gate-active steps, at -3.5 it is 8/9 and 2/3, and at -2.5 more successes (17 versus 9 in train) are touched without covering more failures. The first activation in the failures leaves at least 180 steps for a retry in 7 of the 9 training failures and in target ep 15 (384 steps). The remaining evidence I want is the retry itself. Among the recorded successes that touched the gate (train 15, 16, 18, 23, 54, 67; target 0, 8, 18), I'll extract the timeline: first gate step, first step afterwards where the fingers are fully open (fs > 70), and the step of the final lift. If these episodes consistently go gate state, then fully open fingers, then a lift within a bounded number of steps, the policy's own re-approach works and the gate only makes this sequence happen reliably.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
def timeline(O, A, e):
    gz = O[e, :, 9] * 100
    fs = (O[e, :, 56] - O[e, :, 57]) * 1000
    act = (gz < -3.0) & (A[e, :, 7] > 0); act[:10] = False
    ta = np.where(act)[0]
    if len(ta) == 0: return None
    t0 = ta[0]
    # first lift after the first gate step, then check it stays lifted until the end
    lifted = O[e, :, 2] > 0.84
    # first time after t0 where fs>70 (fingers fully open)
    to = np.where((np.arange(500) > t0) & (fs > 70))[0]
    to = to[0] if len(to) else -1
    # final lift: last transition from not lifted to lifted
    d = np.diff(lifted.astype(int)); up = np.where(d == 1)[0] + 1
    tl = up[-1] if len(up) else -1
    # time spent gate-active, gate-active steps after the open event
    n_after_open = int(act[to:].sum()) if to >= 0 else -1
    return t0, to, tl, int(act.sum()), n_after_open, int(lifted[-1])
print("env ep | first gate t | first fs>70 after | final lift t | gate steps | gate steps after open | success")
for nm, O, A, S, eps in (("TR", TR_O, TR_A, TR_S, [15, 16, 18, 23, 54, 67, 28, 59, 90]), ("TG", TG_O, TG_A, TG_S, [0, 8, 18, 16])):
    for e in eps:
        r = timeline(O, A, e)
        print(nm, f"{e:3d}", r)
# For the successful self-recoveries: how many steps between the fingers being open and the final lift?
rec = []
for nm, O, A, eps in (("TR", TR_O, TR_A, [15, 23, 54, 67, 18, 16]), ("TG", TG_O, TG_A, [0, 8, 18])):
    for e in eps:
        r = timeline(O, A, e)
        if r and r[1] >= 0 and r[2] > r[1]: rec.append(r[2] - r[1])
print("steps from fingers-open to final lift in self-recoveries:", rec, " median", np.median(rec) if rec else None)
```