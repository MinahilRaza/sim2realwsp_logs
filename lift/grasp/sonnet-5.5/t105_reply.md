HYPOTHESIS: In the target, tilted holds that are not lifted are sticky (higher or different friction, so the cube is not re-seated by the policy's chatter), whereas in training the same states resolve within a few steps; releasing a tilted, unlifted cube would force a re-seat and regrasp.

Run 103 showed that the lift drive barely depends on the finger-opening reading: shifting the fs reading by 1-5 mm changes the lift projection by under 0.03 in hold states and under 0.01 pre-lift, so an input offset for the wider finger opening is not a lever. In run 102 the hold phases are chattering in every episode (lag-1 autocorrelation -0.5 to -0.95), with a small net drive. Before designing a second gate, I need to know how long tilted, unlifted holds last in training versus the target and how those episodes end. I'll find runs of consecutive steps with cube tilt above 15 degrees, cube not lifted (z < 0.835), fingers 30-62 mm and eef-to-cube gz above -3 cm, and list run lengths and outcomes for all 120 episodes. If the training runs are short and end in success while the target runs are long, a release gate on that state is justified; if the training runs are also long and still end in success, waiting works and a release would be harmful.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
def tilt_runs(O, A, S, label, tilt_thr=15.0):
    x, y = O[:, :, 3], O[:, :, 4]
    tilt = np.degrees(np.arccos(np.clip(1 - 2*(x*x + y*y), -1, 1)))
    fs = (O[:, :, 56] - O[:, :, 57]) * 1000
    cond = (tilt > tilt_thr) & (O[:, :, 2] < 0.835) & (fs > 30) & (fs < 62) & (O[:, :, 9]*100 > -3.0)
    cond[:, :60] = False
    res = []
    for e in range(O.shape[0]):
        c = cond[e].astype(int)
        if c.sum() == 0: continue
        d = np.diff(np.concatenate([[0], c, [0]]))
        starts = np.where(d == 1)[0]; ends = np.where(d == -1)[0]
        runs = list(zip(starts, ends - starts))
        res.append((e, int(S[e]), runs))
    print(f"{label}: episodes with such states: {len(res)}; total steps {int(cond.sum())}")
    for e, s, runs in res:
        print(f"   ep {e:3d} success={s} runs (start,len): {[(int(a), int(b)) for a, b in runs][:8]}")
    return cond
c_tr = tilt_runs(TR_O, TR_A, TR_S, "TRAIN")
c_tg = tilt_runs(TG_O, TG_A, TG_S, "TARGET")
# tilt in successful pre-lift moments: max tilt over the 10 steps before lift onset, train clean episodes
x, y = TR_O[:, :, 3], TR_O[:, :, 4]
tilt = np.degrees(np.arccos(np.clip(1 - 2*(x*x + y*y), -1, 1)))
mx = []
for e in range(100):
    j = np.where(TR_O[e, :, 2] > 0.84)[0]
    if len(j) and j[0] > 12: mx.append(tilt[e, j[0]-10:j[0]].max())
print("train: max tilt in 10 steps before first lift: quantiles", np.quantile(mx, [.5, .9, .95, 1.0]))
```