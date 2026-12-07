HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 64 saved the baseline: B in W0 columns 2, 9, 12 and b0, plus the rebuilt delay in W2 rows 1 and 9 and the two matching b2 entries. The saved tensors reproduce the intended weights exactly, and a copy is in /work/best_1. Now I look at robot1's steep-positive-yaw case in the recorded data, because the predictor has no contact model and cannot tell me what happens after an unclean touchdown. For the five recorded target episodes with yaw above +34 degrees (seeds 0, 1, 6, 30, 4) and their matched training episodes, I print robot1's path relative to its handle, its pad clearance, its finger opening, its shoulder command and its grasp flag over time. I want to see where robot1 finally grasps in the target at steep yaw, how it gets there from an unclean touchdown (sliding outward, lifting off, or something else), and whether the shoulder press is what holds it back. If the eventual grasps happen after the shoulder command drops, the edit's reduced pressing should help this bin; if they happen through lateral sliding under full press, it may not matter.

```python
def ep_trace(lab, obs, phases, e_, b, r=1, ts=(0, 10, 15, 20, 25, 30, 40, 50, 70, 100, 150, 200, 300, 499), Wx=W_orig):
    P = obs[e_:e_+1].astype(float); rp_ = rel_path(P, r, b)[0]; c = clear_now(P, r, b)[0][0]
    pc = preclip_of(Wx, obs[e_]).reshape(500, 16)
    loc, _ = tips_local(P, r, tip=TIP); pads = loc[0] - np.array([0.0, b + 0.085, b - 0.01])
    print(f'{lab}: ' + ' '.join(f't{t}:({rp_[t, 0]*1000:+.0f},{rp_[t, 1]*1000:+.0f},{rp_[t, 2]*1000:+.0f}|c{c[t]*1000:+.0f}|g{int(phases[e_, t, 2 + r])}|s{pc[t, 8*r+1]:+.1f}|f{obs[e_, t, 65+50*r]*1000:.0f})' for t in ts))
    return pads
print('format: t:(lateral x, radial y, height z mm | c clearance mm | g own grasp flag | s shoulder pre-clip | f finger opening mm)')
for sd_ in (0, 1, 6, 30, 4):
    e_ = int(np.where(tg['seed'] == sd_)[0][0])
    print(f'--- seed {sd_} yaw {yr_tg[e_]:+.1f} target {"S" if succ_t[e_] else "F"} (train {"S" if succ_tr[sd_] else "F"})')
    ep_trace('  TARGET r1', obs_tg, tg['phases'], e_, 0.084)
    ep_trace('  TRAIN  r1', obs_tr, tr['phases'], sd_, 0.07)
# final grasp location of robot1 (first step with grasp flag) in handle frame: target vs train, by yaw bin
for lab, obs, phases, b, yr in (('TRAIN', obs_tr, tr['phases'], 0.07, yr_tr), ('TARGET', obs_tg, tg['phases'], 0.084, yr_tg)):
    for r in (0, 1):
        rp_ = rel_path(obs.astype(float), r, b)
        for lo_, hi_ in ((-61, -20), (-20, 20), (20, 61)):
            sel = [(e_, int(np.argmax(phases[e_, :, 2 + r]))) for e_ in range(len(obs)) if phases[e_, :, 2 + r].any() and lo_ <= yr[e_] < hi_]
            if not sel: continue
            pts = np.array([rp_[e_, t] for e_, t in sel]) * 1000
            print(f'{lab} r{r} yaw [{lo_},{hi_}): n={len(sel)} first-grasp location median (x,y,z) ({np.median(pts[:, 0]):+.0f},{np.median(pts[:, 1]):+.0f},{np.median(pts[:, 2]):+.0f}) iqr x [{np.percentile(pts[:, 0], 25):+.0f},{np.percentile(pts[:, 0], 75):+.0f}] y [{np.percentile(pts[:, 1], 25):+.0f},{np.percentile(pts[:, 1], 75):+.0f}]')
```