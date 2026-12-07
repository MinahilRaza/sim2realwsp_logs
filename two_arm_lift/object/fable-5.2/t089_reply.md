HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall); in addition, at steep positive yaw robot1's outer finger, which hangs beside the 14 cm body in training, lands on top of the wider body.

The recorded target episodes at steep positive yaw show robot1 does eventually grasp there, but late: step 269 in seed 4 (a failure, because robot0 never grasped) and step 151 in seed 30 (a success). So the rim landing in this bin is a slow recovery rather than a hard stall, and the predictor's "unclean" is pessimistic for it. A principled fix for this bin would need a shift of robot1's perceived handle that depends on both pot size and yaw; that is a product of two observation-dependent terms, which a linear first-layer re-reading cannot express. What the first layer can express is a size-gated shift in a fixed world direction, using the same size signal s(x) as B. I will test that in the predictor as a third component: handle1 and gripper1-to-handle1 read as displaced by 10-25 mm along the outward radial direction of the steep-yaw bin, on top of `best_2`. I expect it to help yaw ≥ 40° and I am checking whether it damages the other bins through the lateral component it introduces there. If it raises r1's overall clean share clearly without lowering any bin, I will examine its side effects in grasp and hold; if not, I drop it and record it as a tested alternative.

```python
import numpy as np
F_ = OBS_FIELDS
o0T = init_T
u1 = (o0T[:, 10:12] - o0T[:, 0:2]); u1 = u1 / np.linalg.norm(u1, axis=1, keepdims=True)
u50 = u1[hi_y].mean(0); u50 /= np.linalg.norm(u50)
print('outward radial of handle1 at yaw>=40 (world xy):', np.round(u50, 3), '| at yaw ~0:', np.round(u1[np.abs(yy) < 8].mean(0), 3))
a_vec = np.zeros(119); a_vec[9] = 0.5 * sd[9] / DB; a_vec[12] = 0.5 * sd[12] / DB; a_vec[2] = -sd[2] / DB
s0_ = (0.5 * mu[9] + 0.5 * mu[12] - mu[2] - 0.06) / DB
def add_gated_shift(Wbase, Sh):
    """x' = x + s(x) * Sh on top of an existing edit (uses original W0 for the pathway, same size gate as B)"""
    v_ = W_orig['W0'] @ (Sh / sd)
    Wn = {k: x.copy() for k, x in Wbase.items()}
    Wn['W0'] = Wbase['W0'] + np.outer(v_, a_vec); Wn['b0'] = Wbase['b0'] + v_ * s0_
    return Wn
def Sh_handle1(vxy):
    S_ = np.zeros(119); S_[10:12] = vxy; S_[16:18] = vxy   # handle1 xy and gripper1_to_handle1 xy read as displaced by vxy
    return S_
def ysplit1(res, env):
    c0_, c1_ = res[env]['clean']
    return ' '.join('%.2f/%.2f' % (c0_[(yy >= lo_y) & (yy < hi_y)].mean(), c1_[(yy >= lo_y) & (yy < hi_y)].mean()) for lo_y, hi_y in bins_y)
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