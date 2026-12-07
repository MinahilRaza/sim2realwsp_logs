HYPOTHESIS: In the target environment robot0's gripper closes at half speed, so the finger-velocity signal that holds robot0's arm at the handle while its fingers travel is half as strong; robot0's hand rises before its fingers have clamped handle0, giving high, missed or slipping grasps.

Run 54 completes the check on real target states (robot0 at its handle, fingers travelling, hand not yet risen). The training reference command for robot0 is (-24.6, -6.5, -16.9) mm/step. The original weights in the target give (-16.0, -2.3, -7.0), and scale 2 gives (-27.4, -7.1, -15.8), the closest of the scales tried on all three axes (1.5 undershoots, 2.5 and 3 overshoot). Gripper decisions are unaffected (close in 94.9% of these states before, 95.5% after), and all 20 target episodes shift in the same direction by 4 to 15 mm/step, so the effect does not rest on a few episodes. To finish the comparison of alternatives on equal terms, I will score every candidate still in the kernel on this same real-state test and on side effects in both environments. The candidates are the velocity scales, the top-20-units version, and the fundamentally different "close the gripper earlier" output-bias edit. I expect the bias edit to leave the arm's lift gate unchanged and to flip many gripper decisions, and the units-only edit to fix the vertical command but not the horizontal one.

```python
print({k: type(v).__name__ for k, v in cands.items()})
ref_c0 = cart_cmd(raw_out(W, Strn))[0].mean(0)
def nontrav_change(Wd, O_all, raw0):
    r2 = raw_all(Wd, O_all); still = (np.abs(O_all[..., 67:69]).max(-1) < 0.004)
    d = np.abs(np.clip(r2, -1, 1) - np.clip(raw0, -1, 1))
    return d[still][:, 0:7].mean(), d[still][:, 8:15].mean(), np.mean(np.sign(r2[..., 7]) != np.sign(raw0[..., 7])), d[~still][:, 0:7].mean()
print(f"{'candidate':14s} | TARGET real travelling states: r0 cmd xyz, |dev from train ref|, lift0 frac>5 | grip0 close share | still-finger mean|da| arm0 tgt / train | grip0 sign flips tgt / train | TRAIN travelling states r0 cmd xyz (ref {np.round(ref_c0, 1).tolist()})")
for vn, Wd in cands.items():
    out_ = raw_out(Wd, Stg); c0x = cart_cmd(out_)[0]; l = lift_from_out(out_)[0]
    dev = np.abs(c0x.mean(0) - ref_c0)
    sg = nontrav_change(Wd, obs_tg, raw_tg); sr = nontrav_change(Wd, obs_tr, raw_tr)
    ctr = cart_cmd(raw_out(Wd, Strn))[0].mean(0)
    print(f"{vn:14s} | {np.round(c0x.mean(0), 1).tolist()} dev {np.round(dev, 1).tolist()} lift0>5: {np.mean(l > 5):.2f} | {np.mean(out_[:, 7] > 0):.3f} | {sg[0]:.4f} / {sr[0]:.4f} | {sg[2]:.4f} / {sr[2]:.4f} | {np.round(ctr, 1).tolist()}")
print('train reference lift0>5 share: %.2f' % np.mean(lift0_of(W, Strn) > 5))
```