HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy descends at a fixed rate set by a deeply saturated shoulder command (pre-clip output about 3.3 for robot0 and 2.4 for robot1) timed for the training handle height, so its open fingers reach bar-top height about 10 steps too early, with the gripper still about 5 cm inside the handle bar, land on the rim or a bar and stay pressed there; the absolute gripper-closing and hold heights additionally leave little lift clearance.

The counterfactual confirms that descent timing is the lever, but also that a crude version is not enough: halving the clipped shoulder command of both arms raises the predicted share of clean touchdowns on the 100 target starts from 24% to 55% (robot0) and from 49% to 76% (robot1), still below the training values of 70% and about 90%, and the gripper is still 3-4 cm inside the bar at touchdown, partly because the shoulder itself supplies outward motion. The vertical coordinate change on top does not add anything for the approach. The pre-clip shoulder output is far into saturation during the approach and falls to about 0.8 near the grasp and below zero in the lift, so I need to understand what makes it fall and which hidden units carry the approach-phase descent drive. I will probe the pre-clip shoulder output against perceived height and against individual input groups, decompose it over second-layer units for approach versus later phases, and measure how much each joint contributes to vertical motion during lift and hold, to see what a shoulder change would cost there.

```python
# 1) shoulder pre-clip vs perceived gripper height (consistent virtual shift of that robot), train obs at several times
dzs = np.array([-0.04, -0.02, 0.0, 0.02, 0.04])
for t in (5, 12, 20, 28):
    base = obs_tr[:, t]
    for r in (0, 1):
        vals = [np.median(preclip(W_orig, move_robot(base, r, np.array([0, 0, dz])))[:, 8*r+1]) for dz in dzs]
        gz = np.median(base[:, 15 + 3*r])
        print(f't={t:2d} robot{r} (median g2h_z {gz*1000:+.0f} mm): shoulder pre-clip vs own height shift {dzs}: {np.round(vals, 2)}')

# 2) per-joint contribution to intended vertical offset in lift (t=45..90) and hold (t=300..499), train successes
for name, sl in (('lift t=45..90', slice(45, 91)), ('hold t=300..', slice(300, 500))):
    for r in (0, 1):
        a = act_tr[tr_s][:, sl, 8*r:8*r+7]; Jp, _ = jac_pos(obs_tr[tr_s][:, sl, F[f'robot{r}_joint_pos']], r)
        cz = Jp[..., 2, :] * 0.05 * a * 1000
        print(f'{name} robot{r}: mean action {a.mean((0, 1)).round(2)}; per-joint vertical contribution (mm) {cz.mean((0, 1)).round(1)}; total {cz.sum(-1).mean():.1f}; share |a|>0.98 {(np.abs(a) > 0.98).mean((0, 1)).round(2)}')

# 3) decomposition of shoulder pre-clip over h1 units: approach (t=3..18) vs later phases
H1_tr = policy_forward(W_orig, obs_tr.reshape(-1, 119))[4].reshape(100, 500, 256)
W2o, b2o = W_orig['W2'], W_orig['b2']
for r in (0, 1):
    j = 8*r + 1
    c_app = W2o[j] * H1_tr[:, 3:19].mean((0, 1)); c_gr = W2o[j] * H1_tr[:, 28:45].mean((0, 1)); c_lift = W2o[j] * H1_tr[:, 50:91].mean((0, 1)); c_hold = W2o[j] * H1_tr[:, 300:].mean((0, 1))
    print(f'\nrobot{r} shoulder: bias {b2o[j]:+.2f}; sum of unit contributions: approach {c_app.sum():+.2f}, near-grasp {c_gr.sum():+.2f}, lift {c_lift.sum():+.2f}, hold {c_hold.sum():+.2f}')
    d = c_app - c_hold; order = np.argsort(-d)
    cum = np.cumsum(d[order]); tot = d.sum()
    print(f'   approach-minus-hold difference total {tot:.2f}; top units: number needed for 50% / 80% of it: {(cum < 0.5 * tot).sum() + 1} / {(cum < 0.8 * tot).sum() + 1}; negative-contributing units sum {d[d < 0].sum():.2f}')
    print('   top 12 units (idx: w2, h1 approach, h1 grasp, h1 lift, h1 hold):')
    for k in order[:12]:
        print(f'     {k:3d}: w {W2o[j, k]:+.3f}  h1 {H1_tr[:, 3:19, k].mean():+.2f} {H1_tr[:, 28:45, k].mean():+.2f} {H1_tr[:, 50:91, k].mean():+.2f} {H1_tr[:, 300:, k].mean():+.2f}  diff {d[k]:+.3f}')
print('\n|W2| row norms:', np.linalg.norm(W2o, axis=1).round(2))
```