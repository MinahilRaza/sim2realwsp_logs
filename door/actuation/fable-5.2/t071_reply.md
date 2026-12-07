HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the arm's posture, and the policy, which leans joint 1 toward a posture-dependent target angle, stops pushing at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch.

The second failure mode is an approach failure, and it is timing-sensitive. In training episodes 9, 34, 49, 56 and 78 and in target episode 9, the hand reaches the handle (distance about 0.045 m) while the fingers are still almost closed (0.000-0.003 m at step 40). The fingers then open fully but the hand stays stuck beside the lever for the rest of the episode. The gripper closes during the first 20 steps and needs about 40 steps to reopen, so the outcome depends on a race between the arm's arrival and the fingers opening. Target episode 11 shows the other side of the race: the slower target arm arrives later, the fingers are open (0.034-0.037 m), and the handle is engaged, whereas the same placement fails in training.

This matters for my edit: row 1 at 2.5 makes joint 1 about 15% faster in the near approach, which moves arrival earlier. I need to measure how tight the race is. For every recorded episode I will find the step at which the hand first comes within 0.05 m of the handle and the finger opening at that moment, and relate that to whether the handle was engaged. If engaged episodes arrive with the fingers many steps of opening beyond the failing ones, a few steps earlier arrival is harmless. If the margin is only a few steps, I must limit how much the edit speeds up the near approach.

```python
def race(D, e):
    o = D['obs'][e]; a = D['actions'][e]
    d_ = np.linalg.norm(o[:, 10:13], axis=1)
    t_arr = int(np.argmax(d_ < 0.05)) if (d_ < 0.05).any() else -1
    engaged = (o[:, 13].max() > 0.5) and (d_[60:200].min() < 0.03)
    gap = o[:, 60] - o[:, 61]
    t_open = int(np.argmax(gap > 0.05)) if (gap > 0.05).any() else -1         # fingers mostly open
    t_minclosed = int(np.argmin(gap[:80]))
    return dict(t_arr=t_arr, gap_arr=gap[t_arr], f1_arr=o[t_arr, 60], t_open=t_open, engaged=engaged, t_closed=t_minclosed, gap_min=gap[:80].min(),
                d20=d_[20], d40=d_[40], q1_arr=o[t_arr, 15], proxy=o[0, 3] - o[0, 0], dmin=d_[:200].min())

R_tr = pd.DataFrame([race(tr, e) for e in range(100)]); R_tg = pd.DataFrame([race(tg, e) for e in range(20)])
for nm_, R_ in (("TRAINING", R_tr), ("TARGET", R_tg)):
    print(f"\n{nm_}: engaged {R_.engaged.sum()} of {len(R_)}")
    for flag in (True, False):
        s_ = R_[R_.engaged == flag]
        if len(s_) == 0: continue
        print(f"  engaged={flag}: n={len(s_)}  arrival step (d<0.05): median {s_.t_arr.median():.0f} [{s_.t_arr.min()}..{s_.t_arr.max()}]  finger gap at arrival: median {s_.gap_arr.median()*1000:.1f} mm [{s_.gap_arr.min()*1000:.1f}..{s_.gap_arr.max()*1000:.1f}]"
              f"  step fingers open (>50 mm): median {s_.t_open.median():.0f} [{s_.t_open.min()}..{s_.t_open.max()}]  open minus arrival: median {(s_.t_open - s_.t_arr).median():.0f} [{(s_.t_open - s_.t_arr).min()}..{(s_.t_open - s_.t_arr).max()}]")
print("\nnot-engaged episodes in detail:")
print(pd.concat([R_tr[~R_tr.engaged].assign(env='train'), R_tg[~R_tg.engaged].assign(env='target')]).to_string())
print("\ntarget episodes (all):")
print(R_tg.to_string())
```