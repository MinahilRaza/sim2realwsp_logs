HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The probe has a frame bug, so its numbers cannot be used yet. The helper h_local with its default quaternion gives the handle at (-0.034, 0.032, -0.007) for target ep9 step 100, while the cached gripper-frame array used everywhere else (and for fitting the joint map J) gives (+0.032, +0.034, -0.007). My displaced observations therefore moved the joints in one frame and the position fields in another, which makes them inconsistent. I will identify which quaternion slice and axis convention the cached array uses, rebuild the displacement so joints and positions shift consistently, verify it against real consecutive recorded steps, and rerun the probe. The intended reading stays the same: with open fingers the command should point back at the handle over the displaced range.

```python
# identify the convention of the cached HL arrays
o = Otg[9, 100]
for sl_ in [slice(52, 56), slice(56, 60)]:
    print('h_local with', sl_, h_local(o[None], sl_)[0].round(4))
print('cached HLg[9,100]', HLg[9, 100].round(4))
for sl_ in [slice(52, 56), slice(56, 60)]:
    hh = h_local(Otg, sl_)
    print(sl_, 'max abs diff to cached HLg:', np.abs(hh - HLg).max())
# choose the slice matching the cache
SLQ = slice(52, 56) if np.abs(h_local(Otg, slice(52, 56)) - HLg).max() < 1e-6 else slice(56, 60)
print('using quaternion slice', SLQ)
def displace(o, dhl):
    o2 = o.copy()
    dq = dhl @ Jp
    q = o[14:21] + dq
    o2[14:21] = q; o2[21:28] = np.cos(q); o2[28:35] = np.sin(q)
    R = quat_to_R(o[SLQ])
    deef = -R @ dhl
    o2[49:52] = o[49:52] + deef
    o2[10:13] = o[10:13] - deef
    o2[7:10] = o[7:10] - deef
    o2[35:49] = 0.0
    return o2
d_ = np.array([0.02, -0.01, 0.005])
print('displace check: before', h_local(o[None], SLQ)[0].round(4), 'after', h_local(displace(o, d_)[None], SLQ)[0].round(4))
# validate linearised kinematics on real data: predict hl change and eef world change from recorded joint changes over 10-step windows (free motion, t=10..30)
errs = []; mags = []
for e in range(20):
    for t in range(10, 28, 3):
        dq = Otg[e, t + 8, 14:21] - Otg[e, t, 14:21]
        pred = dq @ J; act = HLg[e, t + 8] - HLg[e, t]
        errs.append(np.linalg.norm(pred - act)); mags.append(np.linalg.norm(act))
print('8-step windows: mean |actual dhl| %.1f mm, mean |pred - actual| %.1f mm' % (1000 * np.mean(mags), 1000 * np.mean(errs)))
```