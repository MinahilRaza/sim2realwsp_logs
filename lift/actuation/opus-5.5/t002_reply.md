HYPOTHESIS: unknown. Target successes have lower returns (~382 vs ~414), which suggests a systematic slowdown (later lift) plus some outright failures, rather than random breakage.

In the target environment the success rate is 16/20 (failures in episodes 1, 2, 4, 15), against 19/20 for the matched training episodes. Even the target episodes that succeed earn about 30 less return, which points to a systematic difference: the lift probably happens later, or the cube drops temporarily. Next I'll compare the timeline of each matched episode: when the gripper reaches the cube, when the fingers close, when the cube first rises above 0.84 m, and how often it falls back. A consistently later lift would suggest slower arm motion or a heavier or more slippery cube. Drops while held would point to grip strength or friction.

```python
def timeline(d, e):
    o = d['obs'][e]; a = d['actions'][e]
    dist = np.linalg.norm(o[:, 7:10], axis=1)
    cz = o[:, 2]
    t_reach = np.argmax(dist < 0.02) if (dist < 0.02).any() else -1
    t_close = np.argmax(a[:, 7] > 0) if (a[:, 7] > 0).any() else -1
    t_lift = np.argmax(cz > 0.84) if (cz > 0.84).any() else -1
    nlift = (cz > 0.84).sum()
    return t_reach, t_close, t_lift, nlift, cz.max(), cz[-1], o[-1, 56:58].sum()
rows = []
for e in range(20):
    rows.append(('tr', e) + timeline(tr, e))
    rows.append(('tg', e) + timeline(tg, e))
df = pd.DataFrame(rows, columns=['env','ep','t_reach','t_close','t_lift','n_lift','czmax','czend','grip_end'])
pd.set_option('display.width', 200)
print(df.round(3).to_string())
```