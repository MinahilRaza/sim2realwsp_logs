HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's descent is feed-forward and timed for the training handle height, so its open fingers reach bar-top height about 10 steps too early (step 15 instead of 25), while the gripper is still about 5 cm inside the handle bar instead of 1.7 cm, land on the rim or a bar and stay pressed there; the absolute hold height also leaves too little lift clearance.

The predictor reproduces the recorded touchdown clearances (correlation 0.97, median difference 1.6 mm in training; 0.91-0.97 on the 20 target episodes), and for the original policy on all 100 target starts it predicts adequate clearance in only 24% (robot0) and 49% (robot1) of cases. The important negative result is that the pure coordinate change does not help: with exact virtual observations the predicted clearance is unchanged (22% and 44%), because re-referencing heights does not delay a feed-forward descent. So that candidate is refuted as a fix for the approach, although its logic may still matter for grasp and lift heights. What the approach needs is a shallower path: less descent per unit of outward motion. Before choosing how to get it, I want to know whether the network has any learned coordination between descent and horizontal alignment that could be reused. I will check in training whether touchdown time and descent rate vary with the horizontal distance the gripper has to cover, and how the commanded descent and outward motion split across joints during the approach.

```python
# 1) Does the policy coordinate descent with horizontal distance? training statistics
for r in (0, 1):
    g0 = obs_tr[:, 0, F[f'gripper{r}_to_handle{r}']]
    hd0 = np.linalg.norm(g0[:, :2], axis=1)                    # initial horizontal distance to handle
    gl0 = g2h_local(obs_tr[:, 0], r) * (np.array([1, 1, 1]) if r == 0 else np.array([-1, -1, 1]))
    td = rec_a[r]; tt = td['t']
    gt = obs_tr[np.arange(100), tt]; gl = g2h_local(gt, r) * (np.array([1, 1, 1]) if r == 0 else np.array([-1, -1, 1]))
    hdt = np.linalg.norm(gt[:, F[f'gripper{r}_to_handle{r}']][:, :2], axis=1)
    zrate = (obs_tr[:, 0, 56 + 50*r] - obs_tr[np.arange(100), tt, 56 + 50*r]) / tt * 1000
    hrate = (hd0 - hdt) / tt * 1000
    print(f'robot{r}: initial horizontal distance (mm) pct 10/50/90: {np.round(np.percentile(hd0, [10, 50, 90]) * 1000)}; local (lateral x, radial y) std: {np.round(gl0[:, :2].std(0) * 1000)}')
    print(f'   corr(t_touch, initial horiz dist) = {np.corrcoef(tt, hd0)[0, 1]:.2f}; corr(descent rate, horiz dist) = {np.corrcoef(zrate, hd0)[0, 1]:.2f}; corr(horizontal closing rate, horiz dist) = {np.corrcoef(hrate, hd0)[0, 1]:.2f}')
    print(f'   corr(horizontal error at touch, initial horiz dist) = {np.corrcoef(hdt, hd0)[0, 1]:.2f}; horiz error at touch pct 10/50/90 (mm): {np.round(np.percentile(hdt, [10, 50, 90]) * 1000)}; corr(sd, horiz dist) = {np.corrcoef(td["sd"], hd0)[0, 1]:.2f}')
    q3 = np.argsort(hd0); lo, hi = q3[:33], q3[-33:]
    print(f'   near third: horiz dist {hd0[lo].mean()*1000:.0f} mm, t_touch {tt[lo].mean():.1f}, descent {zrate[lo].mean():.2f} mm/step, horiz rate {hrate[lo].mean():.2f} mm/step, sd {np.median(td["sd"][lo])*1000:.1f} mm')
    print(f'   far  third: horiz dist {hd0[hi].mean()*1000:.0f} mm, t_touch {tt[hi].mean():.1f}, descent {zrate[hi].mean():.2f} mm/step, horiz rate {hrate[hi].mean():.2f} mm/step, sd {np.median(td["sd"][hi])*1000:.1f} mm')

# 2) action statistics during the free approach (t=3..18): saturation per joint, train
for r in (0, 1):
    a = act_tr[:, 3:19, 8*r:8*r+7]
    print(f'robot{r} approach actions: mean {a.mean((0, 1)).round(2)}  share |a|>0.98: {(np.abs(a) > 0.98).mean((0, 1)).round(2)}')
    Jp, _ = jac_pos(obs_tr[:, 3:19, F[f'robot{r}_joint_pos']], r)
    contrib_z = Jp[..., 2, :] * 0.05 * a * 1000                 # per-joint contribution to intended z offset
    u = (obs_tr[:, 3:19, 7:10] - obs_tr[:, 3:19, 10:13]); u = u / np.linalg.norm(u, axis=-1, keepdims=True); u = u if r == 0 else -u
    contrib_rad = np.einsum('...i,...ij->...j', u, Jp) * 0.05 * a * 1000
    print(f'   per-joint contribution to intended vertical offset (mm): {contrib_z.mean((0, 1)).round(1)}  sum {contrib_z.sum(-1).mean():.1f}')
    print(f'   per-joint contribution to intended radial-out offset (mm): {contrib_rad.mean((0, 1)).round(1)}  sum {contrib_rad.sum(-1).mean():.1f}')
```