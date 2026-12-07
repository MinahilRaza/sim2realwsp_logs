HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The saved weights pass the planned checks. On the 20 recorded target starts the predictor's both-clean share rises from 0.10 to 0.45 (robot0 0.30 → 0.75, robot1 0.55 → 0.65), and 4 of the 10 recorded failures become clean for both robots. Robot1's zero crossing in the target hold moves from about +0.3 cm to about +2.2 cm, so the held pot should sit near 13.7 cm; training's crossing is unchanged; lift intent after both grasps is +21.6 / +13.1 mm/step against training's +27.1 / +13.9. I also note the yardstick's limits honestly: under the original policy a predicted-clean touchdown was followed by a grasp within 100 steps in 14 of 17 recorded cases, and an unclean one in 7 of 23, so it discriminates but is far from exact. One audit number still needs a direction check: gripper command signs flip in 15-17% of recorded target states in the "one grasped" and "approach 15-40" phases. If the flips make a grasping robot open its fingers, that would be a real hazard introduced by B; if they are the not-yet-grasping robot holding its fingers open longer while it waits above the handle, they are the intended consequence of the delay. I will split the gripper commands by robot role (grasping vs not grasping) under original, B and saved weights.

```python
import numpy as np
def grip_roles(lab, obsA, ph, Wlist):
    g0_, g1_, lf_ = ph[:, :, 2], ph[:, :, 3], ph[:, :, 4]
    t_ = np.arange(500)[None, :] * np.ones((ph.shape[0], 1), int)
    sets_ = {'r0 grasping (r1 not)': (g0_ & ~g1_, 0), 'r1 grasping (r0 not)': (g1_ & ~g0_, 1),
             'r0 NOT grasping, r1 grasping': (g1_ & ~g0_, 0), 'r1 NOT grasping, r0 grasping': (g0_ & ~g1_, 1),
             'r0 no grasp either, t15-40': (~g0_ & ~g1_ & (t_ >= 15) & (t_ <= 40), 0), 'r1 no grasp either, t15-40': (~g0_ & ~g1_ & (t_ >= 15) & (t_ <= 40), 1),
             'r0 no grasp either, t>40': (~g0_ & ~g1_ & (t_ > 40), 0), 'r1 no grasp either, t>40': (~g0_ & ~g1_ & (t_ > 40), 1),
             'r0 both grasped': (g0_ & g1_, 0), 'r1 both grasped': (g0_ & g1_, 1)}
    for nm_s, (m_, r) in sets_.items():
        X_ = obsA[m_]
        if len(X_) < 5: continue
        z_ = -X_[:, 15 + 3 * r] * 1000        # gripper height above own handle site, mm
        line = f'{lab} {nm_s:30s} n={len(X_):5d} (grip height above handle med {np.median(z_):+5.0f} mm): close-cmd share '
        base_ = None
        for nm_, Wx_ in Wlist:
            a_ = policy_act(Wx_, X_.astype(np.float32))[:, 8 * r + 7]
            if base_ is None: base_ = a_
            line += f'{nm_} {np.mean(a_ > 0):.2f} '
            if nm_ != Wlist[0][0]:
                line += f'(close->open {np.mean((base_ > 0) & (a_ <= 0)):.2f}, open->close {np.mean((base_ <= 0) & (a_ > 0)):.2f}) '
        print(line)
WLg = [('orig', W_orig), ('B', W_B), ('saved', W_fin)]
grip_roles('TRAIN ', obs_trA, ph_tr_, WLg)
grip_roles('TARGET', obs_tgA, ph_tg_, WLg)
```