HYPOTHESIS: In the target environment the arm's joint actuation is weaker and delayed (the same command gives about 1/1.54 of the training joint motion, roughly two steps late), so the handle-turning push from joint 1 is backed off by the policy's posture schedule before the latch releases at about 1.2 rad, and the handle stalls at 1.0-1.16 rad.

Run 81 confirmed that `/work/edited` is exactly the `best_3` edit: W2/b2 row 1 times 3.0, W0 columns 39 and 41 times 0.65, W0 column 43 times 1/3, with b0 corrections, and W1/b1 untouched. On all recorded states only joint 1's command changes materially (mean absolute change 0.12-0.28), while other arm commands change by 0.00-0.07 outside the approach (wrist command a4 up to 0.11-0.15 in the approach, from the wrist-velocity reading change). Gripper sign flips stay at or below 3%. The mechanism is visible in the phase means: the near-approach push rises from +0.67 to +0.77, and because the row scaling keeps the zero crossing of the posture schedule, the equilibrium in the hold phase is unchanged. The mean a1 in the target "turn" phase barely moves (+0.53 to +0.50) because the recorded failing episodes sit in over-travelled stalled states where the original command is already near zero or negative; those states should not be reached once the push stays saturated longer. I will now record the final headline numbers (success counts, final handle and hinge angles of the failing target episodes versus their matched training episodes) and write the last findings to the notes. Nothing in this run changes the weights.

```python
import numpy as np, pandas as pd

tr = np.load("/data/train_rollouts.npz"); tg = np.load("/data/target_rollouts.npz")
print("train success:", int(tr["success"].sum()), "/", len(tr["success"]), "| first 20:", int(tr["success"][:20].sum()), "/ 20")
print("target success:", int(tg["success"].sum()), "/", len(tg["success"]))
print("mean return train(all) %.1f | train(first 20) %.1f | target %.1f" % (tr["episode_return"].mean(), tr["episode_return"][:20].mean(), tg["episode_return"].mean()))

rows = []
for i in range(20):
    ho_t = np.abs(tg["obs"][i, :, 13]); hi_t = tg["obs"][i, :, 6]
    ho_s = np.abs(tr["obs"][i, :, 13]); hi_s = tr["obs"][i, :, 6]
    d_t = np.linalg.norm(tg["obs"][i, :, 10:13], axis=-1)
    rows.append(dict(ep=i, tgt_ok=bool(tg["success"][i]), trn_ok=bool(tr["success"][i]),
                     tgt_handle_max=round(float(ho_t.max()), 3), tgt_hinge_end=round(float(hi_t[-1]), 3),
                     tgt_q1_max=round(float(tg["obs"][i, :, 15].max()), 3), trn_q1_max=round(float(tr["obs"][i, :, 15].max()), 3),
                     tgt_min_dist=round(float(d_t.min()), 3),
                     trn_open_step=int(np.argmax(hi_s > 0.3)) if (hi_s > 0.3).any() else -1,
                     tgt_open_step=int(np.argmax(hi_t > 0.3)) if (hi_t > 0.3).any() else -1))
df = pd.DataFrame(rows)
print(df.to_string(index=False))

note = """

## FINAL CHECKS (runs 80-81) - submitted edit = /work/best_3 = /work/edited (verified identical in run 81)
- Run 80: opening drive (identified response g_open = [0.44,-0.49,1.1,0.3,0.1,0.14,-0.11]) on recorded target successes:
  original 1.24/1.30/1.48/1.62/1.56 by hinge bin, saved edit 1.19/1.19/1.29/1.55/1.64 -> opening still strongly driven.
  Synthetic late-release states (q1 0.88-0.95 over-travelled, door at phi 0.06-0.25): drive 1.39-2.07 (original 1.61-1.88) -> door still opens after a late release.
- Run 81: diff vs original = W2,b2 row 1 x3.0 ; W0 cols 39,41 x0.65 ; W0 col 43 x1/3 ; b0 corrections ; W1,b1 unchanged.
  Mean |clipped action change| on recorded states: a1 0.12-0.28, other arm commands 0.00-0.07 outside approach (a4 0.11-0.15 in approach), gripper sign flips <= 3%.
  a1 near approach +0.67 -> +0.77 (target), +0.62 -> +0.79 (train); hold -0.04 -> -0.12 (same zero crossing, 3x restoring gain).
- Prediction: target success ~0.85 (0.77-0.91), from 0.55 observed (11/20); training env somewhat below its 0.95.
"""
with open("/work/notes.md", "a") as f:
    f.write(note)
print("notes updated")
```