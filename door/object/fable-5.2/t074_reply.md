HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The traces make the trained manoeuvre explicit: the hand arrives with its centre about 4 mm beyond the lever tip, the door-side finger crosses behind the lever just past the tip, then the hand sweeps about 45 mm inward along the lever with the lever between the open fingers, and only then presses down. Five of the six training failures are episodes where the hand came in too low (minimum height -17 to -21 mm in the handle frame, against -11.3 ± 2.1 mm and never below -15.3 mm in successes) and jammed before the sweep. Under V4 the true hand is about 5 mm higher than the ideal shifted pose in the approach and the target lever top is about 6 mm lower, so this jam should be less likely in the target, not more. The weaker predicted margin is the hook overlap after the sweep (median 27 mm, 5th percentile 16 mm, minimum 7.5 mm). I will now look at which episodes populate the low tail of predicted overlap and crossing clearance under V4, as a function of door yaw and placement, to see whether the low tail is a systematic door-yaw effect (which a robust fix should cover across the whole range of door rotations) or just scatter.

```python
M4 = margins(D_true4, -20.0).copy()
M4['yaw'] = yaw_ep[M4.ep.astype(int).values]; M4['x0'] = x0_tr[M4.ep.astype(int).values, 0]
Sref = S_.set_index('ep'); M4i = M4.set_index('ep')
M4i['train_overlap'] = Sref.overlap; M4i['train_clear'] = Sref.cross_clear; M4i['d_overlap'] = M4i.overlap - M4i.train_overlap; M4i['d_clear'] = M4i.cross_clear - M4i.train_clear
print("change vs training geometry (V4 predicted target minus train): overlap mean %.1f sd %.1f | clearance mean %.1f sd %.1f" % (M4i.d_overlap.mean(), M4i.d_overlap.std(), M4i.d_clear.mean(), M4i.d_clear.std()))
for dep in ['overlap', 'd_overlap', 'cross_clear', 'd_clear', 'train_overlap']:
    sl, ic, rr, pp, se = stats.linregress(M4i.yaw, M4i[dep]); print(f"  {dep:14s} vs yaw: slope {sl:+7.1f} mm/rad (r={rr:+.2f}) -> at yaw -0.10: {ic - 0.10*sl:5.1f}, at +0.14: {ic + 0.14*sl:5.1f}")
order = np.argsort(M4i.yaw.values); nq = len(order) // 5
print("by door-yaw quintile: yaw | predicted overlap min/median | predicted crossing clearance min/median | train overlap median")
for k_ in range(5):
    ii = M4i.iloc[order[k_ * nq:(k_ + 1) * nq if k_ < 4 else len(order)]]
    print(f"  yaw {ii.yaw.mean():+.3f}: overlap {ii.overlap.min():5.1f}/{ii.overlap.median():5.1f} | clearance {ii.cross_clear.min():5.1f}/{ii.cross_clear.median():5.1f} | train overlap {ii.train_overlap.median():5.1f}, train clearance {ii.train_clear.median():4.1f}")
print("lowest predicted overlaps:"); print(M4i.sort_values('overlap')[['yaw', 'x0', 'overlap', 'train_overlap', 'cross_clear', 'train_clear', 'hook_y']].head(8).round(1).to_string())
print("lowest predicted crossing clearances:"); print(M4i.sort_values('cross_clear')[['yaw', 'x0', 'cross_clear', 'train_clear', 'overlap']].head(6).round(1).to_string())
```