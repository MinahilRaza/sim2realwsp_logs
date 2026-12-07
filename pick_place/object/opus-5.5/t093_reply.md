HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The run 80 result of 0.94 is not reproducible. With the current geometric settings (hand perceived 3.7 cm higher, carton centre 1.85 cm higher), the transform and the weight edit F2m give identical results: target 0.62 good / 0.17 above, train 0.97. So the run 80 numbers must have used a larger shift and should be discarded. The edit moves the first close only about 2.1-2.7 cm deeper, not the full 3.7 cm. In perceived coordinates the policy closes at about 0.94 instead of 0.93, so it partly keeps its timing.

To judge candidates by predicted success rather than an arbitrary 1.5 cm threshold, I will calibrate P(success | first-close depth below the carton top) from the recorded episodes (100 train, 20 target). I will also look at the target labels: if the seed selection implies a target success rate near 25-35%, that agrees with base "good" = 0.34 and supports the surrogate as a predictor.

```python
print(tgl[['seed','label','episode_return','grasp','lift','carry','place','back_off']].to_string())
rtr_ = recorded_cross(tr['obs'], t0=30, top=TOP_TR); rtg_ = recorded_cross(tg['obs'], t0=30, top=TOP_TG)
s_tr = tr['success'].astype(bool); s_tg = tg['success'].astype(bool)
bins_ = [-0.1, 0.0, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.2]
for lab, r_, s_ in [('train', rtr_, s_tr), ('target', rtg_, s_tg)]:
    d_ = np.where(np.isnan(r_[:,1]), -0.05, r_[:,1]); ix = np.digitize(d_, bins_)
    print(lab, 'depth bins', [(f"{bins_[k-1]*100:.1f}-{bins_[k]*100:.1f}", int((ix==k).sum()), round(float(s_[ix==k].mean()),2) if (ix==k).any() else None) for k in range(1,len(bins_))])
print('target per-ep depth(cm), success:', [(int(tg['seed'][i]), round(100*rtg_[i,1],1), int(s_tg[i])) for i in range(20)])
```