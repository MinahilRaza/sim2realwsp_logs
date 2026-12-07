HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The shift vector the first layer computes is accurate where it matters: within 1 mm in the approach for every door yaw in the data, within 4.5 mm while turning, and within 6-9 mm with the door open (mostly a door-normal error from the yaw estimate when the lever points straight down, worth at most about 0.02 rad of door angle). One group stands out: 2588 training states with the handle angle below -0.02 rad show errors up to 22 mm. The handle is nudged slightly negative during the approach in some episodes, which is exactly when the finger passes the lever tip, so I need to know when these states occur and how large the error is at those moments. I will list the error against handle angle, hinge angle, time and episode outcome for these states. If large errors only occur in failed episodes or late states, they are harmless; if they occur at crossing time, the handle-angle term of the yaw estimate needs a fix.

```python
e_all, mag_all = shift_error(O_trn_all, lR.reshape(-1, 3), nR.reshape(-1, 3), uR.reshape(-1, 3))
en_all = np.linalg.norm(e_all, axis=1).reshape(100, 500); q2d = obs_trn[:, :, 13]; h2d = obs_trn[:, :, 6]
neg = q2d < -0.02
print("states with q<-0.02: total", neg.sum(), "| in successful eps", (neg & suc_tr[:, None]).sum(), "| in failed eps", (neg & ~suc_tr[:, None]).sum())
for nm_, mk in [('success eps', neg & suc_tr[:, None]), ('failed eps', neg & ~suc_tr[:, None])]:
    if mk.sum() == 0: continue
    print(f"  {nm_}: q min {q2d[mk].min():.3f} mean {q2d[mk].mean():.3f} | hinge max {h2d[mk].max():.3f} | t range {np.argwhere(mk)[:,1].min()}..{np.argwhere(mk)[:,1].max()} | err mean {en_all[mk].mean():.1f} 95% {np.percentile(en_all[mk],95):.1f} max {en_all[mk].max():.1f}")
# error as function of q for door-closed states (all eps)
for lo_, hi_ in [(-0.6, -0.2), (-0.2, -0.1), (-0.1, -0.05), (-0.05, -0.02), (-0.02, 0.02), (0.02, 0.1)]:
    mk = (q2d >= lo_) & (q2d < hi_) & (h2d < 0.05)
    if mk.sum(): print(f"  q in [{lo_:+.2f},{hi_:+.2f}) n={mk.sum():5d} (success-ep states {(mk & suc_tr[:, None]).sum():5d}) err mean {en_all[mk].mean():5.1f} max {en_all[mk].max():5.1f} | along {e_all.reshape(100,500,3)[mk][:,0].mean():+5.1f} normal {e_all.reshape(100,500,3)[mk][:,1].mean():+5.1f}")
print("handle angle range in data: train min", q2d.min(), "target min", obs_tg[:, :, 13].min())
# at crossing time in successful episodes: q and shift error
tc_ = S_.t.astype(int).values; ep_ = S_.ep.astype(int).values
print("at finger-crossing time (train successes): q mean %.3f min %.3f max %.3f | shift err mean %.2f max %.2f mm" % (q2d[ep_, tc_].mean(), q2d[ep_, tc_].min(), q2d[ep_, tc_].max(), en_all[ep_, tc_].mean(), en_all[ep_, tc_].max()))
win = np.array([en_all[e_i, max(0, t_i - 10):t_i + 25].max() for e_i, t_i in zip(ep_, tc_)]); qwin = np.array([q2d[e_i, max(0, t_i - 10):t_i + 25].min() for e_i, t_i in zip(ep_, tc_)])
print("window crossing-10..+25 steps: max shift err per episode: median %.2f, 95%% %.2f, max %.2f mm | min q in window: median %.3f, min %.3f" % (np.median(win), np.percentile(win, 95), win.max(), np.median(qwin), qwin.min()))
```