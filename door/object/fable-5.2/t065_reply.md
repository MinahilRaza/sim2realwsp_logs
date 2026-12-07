HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The start of the episode looks manageable: across training episodes the initial hand position along the lever already varies by ±60 mm (sd 28 mm) because of door placement and yaw, and the policy funnels that down to an sd of about 9-12 mm by step 35-40. The original policy also responds to an extra 45 mm outward displacement with a restoring command of -6 to -15 mm/step at every time in the reach, and opens the gripper more (as it should before the finger passes the tip). Under the edit the virtual start is 45 mm further out, which lies inside the training range for 55% of episodes and up to 45 mm beyond it for the rest. To estimate what that does at the critical moment, I will measure in the training data how much of the initial along-lever offset survives to the finger crossing and to the early turn: regress the finger position at crossing, the crossing time and the hook position on the initial position. A slope near zero means the funnel has fully converged by the crossing, so an extra 45 mm start offset would not change the crossing geometry; a slope of 0.1 or more would mean several millimetres of error and call for a correction. I also check the restoring response specifically for the episodes with the largest initial offset, where the virtual start is furthest outside the training range.

```python
S_ = S_.copy(); S_['x0'] = x0_tr[S_.ep.astype(int).values, 0]; S_['y0'] = x0_tr[S_.ep.astype(int).values, 1]; S_['z0'] = x0_tr[S_.ep.astype(int).values, 2]
S_['hand_x_cross'] = [loc_tr[int(e_), int(t_), 0] * 1e3 for e_, t_ in zip(S_.ep, S_.t)]
for dep in ['f1x', 'hand_x_cross', 't', 'cross_clear', 'hook_x', 'overlap', 'f1y', 'f1z']:
    sl, ic, rr, pp, se = stats.linregress(S_.x0, S_[dep])
    print(f"  {dep:13s} vs initial along-lever pos x0: slope {sl:+.3f} (se {se:.3f}), r={rr:+.2f}, p={pp:.2g} -> predicted change for +45 mm start: {sl*45:+.1f}")
# by tercile of x0
qx = np.quantile(S_.x0, [0, 1/3, 2/3, 1])
for k_ in range(3):
    mk = (S_.x0 >= qx[k_]) & (S_.x0 <= qx[k_ + 1])
    print(f"  x0 tercile [{qx[k_]:6.1f},{qx[k_+1]:6.1f}] n={mk.sum()}: t_cross {S_.t[mk].mean():.1f} | f1x at crossing {S_.f1x[mk].mean():.1f} sd {S_.f1x[mk].std():.1f} | clearance {S_.cross_clear[mk].mean():.1f} min {S_.cross_clear[mk].min():.1f} | hook_x {S_.hook_x[mk].mean():.1f} | overlap {S_.overlap[mk].mean():.1f}")
print("failed train episodes x0:", np.round(x0_tr[~suc_tr, 0], 1))
# restoring response for the episodes with the largest x0 (virtual start furthest outside the training range)
top = S_.sort_values('x0').ep.astype(int).values[-20:]
print("top-20 x0 episodes: x0 range [%.1f, %.1f]" % (x0_tr[top, 0].min(), x0_tr[top, 0].max()))
for t_ in [0, 5, 10, 20, 30]:
    O_ = obs_trn[top, t_].astype(np.float64); l_ = LEV[top, t_]; n_ = NRM[top, t_]; u_ = np.cross(l_, n_)
    tw0, a0_ = twist_net(Worig, O_); v0 = tw0[:, :3] * 1e3; line = f"  t={t_:2d}: baseline cmd along {(v0*l_).sum(1).mean():+6.1f} |"
    for d_ in [0.015, 0.030, 0.045]:
        Oc = cf_obs(O_, d_ * l_); tw, a_ = twist_net(Worig, Oc); dv = (tw[:, :3] - tw0[:, :3]) * 1e3
        line += f" d={d_*1e3:2.0f}: d(along) {(dv*l_).sum(1).mean():+6.1f} (min {(dv*l_).sum(1).min():+5.1f}, max {(dv*l_).sum(1).max():+5.1f}) grip {np.mean(a_[:,7]-a0_[:,7]):+.2f} |"
    print(line)
```