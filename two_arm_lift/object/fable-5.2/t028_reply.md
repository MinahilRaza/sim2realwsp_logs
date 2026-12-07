HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's approach is a saturated joint motion toward a grasp posture referenced to the training handle height: the shoulder needs only about 0.092 rad to bring the fingers to bar-top height in the target (0.20 rad in training) but still runs at full speed, so the fingers arrive about 10 steps early with the gripper still about 5 cm inside the handle bar, land on the rim or a bar and stay pressed there; the absolute hold height additionally leaves little lift clearance.

No individual second-layer unit is a clean approach indicator: the best candidates still vary by 0.4-0.8 across later states, so the approach signal is a population code and a single-unit re-weighting is not justified. The requirement itself is now clear: during the open-gripper descent the shoulder command should sit near 0.46 (the ratio of shoulder travel to touchdown, 0.092/0.20) instead of saturating, and it must be unchanged once the grasp, lift and hold begin. Because the saturation depth varies (pre-clip 2.6-3.9 for robot0, 1.0-3.3 for robot1), I need to see how well a subtraction along a population direction can do this. I will build candidate directions from class means of the second hidden layer (early approach against closing, with lift and hold projected out), and for each look at the resulting shoulder command phase by phase, including its spread and how often it would turn negative before the grasp, on training states, target states and virtual-shifted target states. If the modified command stays positive and moderate through approach and closing, and unchanged in lift and hold, the direction is usable; if it goes negative before the grasp, it is not.

```python
def unit(v): return v / np.linalg.norm(v)
def cls_mean(sl, sel=np.arange(100)): return H1_tr[sel][:, sl].reshape(-1, 256).mean(0)
m_early = cls_mean(slice(3, 13)); m_mid = cls_mean(slice(14, 22)); m_td = cls_mean(slice(24, 30)); m_close = cls_mean(slice(33, 41))
m_lift = cls_mean(slice(50, 91), tr_s); m_hold = cls_mean(slice(150, 500), tr_s)

def make_dir(m_hi, m_lo, flat_classes):
    """direction along (m_hi - m_lo) with the differences (m_c - m_lo) of the classes that should stay flat projected out (Gram-Schmidt on class means)"""
    d = m_hi - m_lo; B = []
    for mc in flat_classes:
        v = mc - m_lo
        for bvec in B: v = v - (v @ bvec) * bvec
        if np.linalg.norm(v) > 1e-9: B.append(unit(v))
    for bvec in B: d = d - (d @ bvec) * bvec
    scale = d @ (m_hi - m_lo)          # projection value at m_hi is 1 after normalisation: phi(h) = d.(h - m_lo)/scale
    return d / scale

DIRS = {'e1 app-post': (make_dir(m_early, (m_lift + m_hold) / 2, []), (m_lift + m_hold) / 2),
        'ec early-close': (make_dir(m_early, m_close, []), m_close),
        'ec2 early-close, lift&hold flat': (make_dir(m_early, m_close, [m_lift, m_hold]), m_close),
        'et early-td, lift&hold&close flat': (make_dir(m_early, m_td, [m_close, m_lift, m_hold]), m_td)}
tsl = {'t3-12': slice(3, 13), 't14-18': slice(14, 19), 't19-24': slice(19, 25), 't25-30': slice(25, 31), 't31-34': slice(31, 35), 't35-40': slice(35, 41), 't41-50': slice(41, 51), 'lift50-90': slice(50, 91), 'hold150+': slice(150, 500)}
for name, (dvec, mref) in DIRS.items():
    phi = (H1_tr - mref) @ dvec
    print(f'\n{name}: |d| = {np.linalg.norm(dvec):.3f}; readout change per unit phi if fully removed: shoulder0 {W2o[1] @ (dvec/ (dvec@dvec)) :+.2f}')
    for k, sl in tsl.items():
        sel = tr_s if k in ('lift50-90', 'hold150+') else np.arange(100)
        p = phi[sel][:, sl].ravel()
        print(f'   {k:10s} phi pct 5/50/95: {np.percentile(p, [5, 50, 95]).round(2)}   shoulder pre-clip r0 median {np.median(pc_tr[sel][:, sl, 1]):+.2f}  r1 {np.median(pc_tr[sel][:, sl, 9]):+.2f}')
```