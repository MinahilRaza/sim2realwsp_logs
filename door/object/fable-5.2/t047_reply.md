HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

This result has a surprise I must resolve before going further: in training there are no states with handle angle above 1.3 rad while the door is still closed, and only 177 with 0.8-1.3 rad, so in training the door apparently starts opening at a much smaller handle angle than the 0.8-1.1 rad the failing target episodes reach. Target episodes 0 and 7 even turned the handle to 1.44-1.56 rad and opened the door only partly (0.16-0.19 rad). That could mean the latch itself needs more handle rotation in the target (a second or alternative difference), or it could be a side effect of how the hand holds the short lever. I will compare directly: the handle angle at which the hinge first moves in each environment, the maximum hinge angle reached as a function of the handle angle, and time series of handle and hinge for a few matched episodes. If the door stays shut in the target at handle angles where it already opens in training, the latch release threshold is different and my diagnosis needs to change.

```python
def first_idx(mask):
    return int(np.argmax(mask)) if mask.any() else -1
print("TRAIN: handle angle q when hinge first > 0.01 / > 0.05, qmax over episode")
rows_ = []
for i in range(100):
    q = obs_trn[i, :, 13]; h_ = obs_trn[i, :, 6]
    t1 = first_idx(h_ > 0.01); t5 = first_idx(h_ > 0.05)
    rows_.append((q[t1] if t1 >= 0 else np.nan, q[t5] if t5 >= 0 else np.nan, q.max(), t1, h_[-1]))
rows_ = np.array(rows_)
ok = ~np.isnan(rows_[:, 0])
print("  q at hinge>0.01: pctl 0/5/50/95/100", np.round(np.nanpercentile(rows_[ok, 0], [0, 5, 50, 95, 100]), 3))
print("  q at hinge>0.05: pctl 0/5/50/95/100", np.round(np.nanpercentile(rows_[ok, 1], [0, 5, 50, 95, 100]), 3))
print("  qmax: pctl 0/5/50/95/100", np.round(np.nanpercentile(rows_[ok, 2], [0, 5, 50, 95, 100]), 3))
print("TARGET per episode: q at hinge>0.01, at >0.05, qmax, t(h>0.01), hinge max, hinge end")
for i in range(20):
    q = obs_tg[i, :, 13]; h_ = obs_tg[i, :, 6]
    t1 = first_idx(h_ > 0.01); t5 = first_idx(h_ > 0.05)
    print(f"  ep{i:2d} q@h>.01={q[t1] if t1>=0 else np.nan:5.2f} q@h>.05={q[t5] if t5>=0 else np.nan:5.2f} qmax={q.max():.2f} t1={t1:4d} hmax={h_.max():.3f} hend={h_[-1]:.3f} | train: q@h>.01={rows_[i,0]:.2f} qmax={rows_[i,2]:.2f} t1={int(rows_[i,3])}")
# hinge mobility vs q: in both envs, max hinge angle seen while q in bins (door closed states only: hinge<0.05)
bins_q = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.58]
for nm_, O_ in [('train', obs_trn), ('target', obs_tg)]:
    q = O_[:, :, 13].ravel(); h_ = O_[:, :, 6].ravel()
    print(nm_, [(f"{bins_q[k]:.1f}-{bins_q[k+1]:.1f}", int(((q >= bins_q[k]) & (q < bins_q[k+1])).sum()), round(float(h_[(q >= bins_q[k]) & (q < bins_q[k+1])].max()), 3) if ((q >= bins_q[k]) & (q < bins_q[k+1])).any() else None) for k in range(len(bins_q) - 1)])
for i in [0, 1, 7, 3]:
    print(f"--- ep {i}: t | train q, hinge | target q, hinge")
    for t_ in list(range(20, 140, 8)) + [160, 200, 300, 400, 499]:
        print(f"   t={t_:3d} | {obs_trn[i,t_,13]:5.2f} {obs_trn[i,t_,6]:6.3f} | {obs_tg[i,t_,13]:5.2f} {obs_tg[i,t_,6]:6.3f}")
```