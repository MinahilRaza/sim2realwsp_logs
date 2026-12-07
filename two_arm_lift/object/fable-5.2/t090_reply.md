HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall); in addition, at steep positive yaw robot1's outer finger, which hangs beside the 14 cm body in training, lands on top of the wider body.

The run failed on a bookkeeping error, not on the test itself: the steep-yaw mask `hi_y` had been overwritten by a loop variable in the previous run, so the radial direction came out as a scalar. Nothing was learned about the third component yet. I will rerun the same test with a freshly named mask and non-clashing loop variables. The question is unchanged: does a size-gated, fixed-direction shift of robot1's perceived handle raise the steep-yaw bin without lowering the others, and is training exactly untouched (it should be, since the gate is zero for the training pot)?

```python
import numpy as np
steep = yy >= 40
o0T = init_T
u1 = (o0T[:, 10:12] - o0T[:, 0:2]); u1 = u1 / np.linalg.norm(u1, axis=1, keepdims=True)
u50 = u1[steep].mean(0); u50 = u50 / np.linalg.norm(u50)
print('outward radial of handle1 at yaw>=40 (world xy):', np.round(u50, 3), '| at yaw ~0:', np.round(u1[np.abs(yy) < 8].mean(0), 3), '| at yaw<=-40:', np.round(u1[yy <= -40].mean(0), 3))
def ysplit1(res, env):
    c0_, c1_ = res[env]['clean']
    return ' '.join('%.2f/%.2f' % (c0_[(yy >= a_) & (yy < b_)].mean(), c1_[(yy >= a_) & (yy < b_)].mean()) for a_, b_ in bins_y)
print('yaw bins:', bins_y, ' entries r0/r1 clean')
base_res = CMP['best_2 (3.03/1.41)']
print(f'{"best_2":28s} TARGET r0 {base_res["TARGET"]["clean"][0].mean():.2f} r1 {base_res["TARGET"]["clean"][1].mean():.2f} both {(base_res["TARGET"]["clean"][0] & base_res["TARGET"]["clean"][1]).mean():.2f} | {ysplit1(base_res, "TARGET")}')
HRES = {}
perp50 = np.array([-u50[1], u50[0]])
for lab_, dirv in [('radial@50', u50), ('world +y', np.array([0.0, 1.0])), ('world -x', np.array([-1.0, 0.0])), ('world +x', np.array([1.0, 0.0])), ('perp@50', perp50)]:
    for dl in ([0.010, 0.015, 0.020, 0.025] if lab_ == 'radial@50' else [0.015]):
        Wh = add_gated_shift(W_final2, Sh_handle1(dl * dirv))
        r_ = eval_cand(f'{lab_} {dl*1000:.0f}mm', Wh, show=False)
        HRES[(lab_, dl)] = r_
        cT = r_['TARGET']['clean']; cR = r_['TRAIN']['clean']
        same_tr = np.array_equal(cR[0], base_res['TRAIN']['clean'][0]) and np.array_equal(cR[1], base_res['TRAIN']['clean'][1])
        print(f'{lab_ + " %.0fmm" % (dl*1000):28s} TARGET r0 {cT[0].mean():.2f} r1 {cT[1].mean():.2f} both {(cT[0] & cT[1]).mean():.2f} | {ysplit1(r_, "TARGET")} | TRAIN r0 {cR[0].mean():.2f} r1 {cR[1].mean():.2f} (identical to best_2: {same_tr})')
```