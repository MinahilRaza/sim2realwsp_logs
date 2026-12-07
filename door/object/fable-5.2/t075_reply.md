HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The overlap deficit is uniform across episodes (-7.0 ± 0.3 mm relative to training), so it is the systematic shortfall of the joint map during the early turn, and the low tail simply mirrors the training policy's own door-yaw dependence: at the most negative yaw training already hooks with only 15-19 mm of overlap, which becomes 7.5-11 mm under V4. During the turn itself the lever is pushed by the palm, which overlaps the lever by far more than the finger does; the finger hook matters most when the door is pulled open. So before deciding whether the early-turn deficit needs fixing, I will compute the predicted finger overlap and finger depth behind the lever in the release and pull phases, where V4's effective shift is 43-47 mm, and compare with training. If the pull-phase hook matches training, the early-turn deficit is cosmetic; if it is also clearly short, I will add the door-angle-dependent correction of the vertical column.

```python
def finger_phase_stats(D, eps, tip_mm):
    rows = []
    for i in eps:
        f1, f2, xdir, A_ = finger_tracks(D, i); o = D['obs'][i]; q = o[:, 13]; h_ = o[:, 6]
        for nm_, mk in [('early turn 0.15<q<0.7', (q > 0.15) & (q < 0.7) & (h_ < 0.02)), ('late turn 0.7<q<1.13', (q >= 0.7) & (q < 1.13) & (h_ < 0.05)), ('release q>1.13,h<0.05', (q >= 1.13) & (h_ < 0.05)),
                        ('pull 0.05<h<0.3', (h_ >= 0.05) & (h_ < 0.3)), ('hold h>0.3', h_ >= 0.3)]:
            if mk.sum() < 2: continue
            rows.append(dict(ep=i, phase=nm_, overlap=tip_mm - f1[mk, 0].mean() * 1e3 + 10.5, min_overlap=tip_mm - f1[mk, 0].max() * 1e3 + 10.5, f1y=f1[mk, 1].mean() * 1e3, f2y=f2[mk, 1].mean() * 1e3,
                             f1z=f1[mk, 2].mean() * 1e3, gap=(o[mk, 60] - o[mk, 61]).mean() * 1e3))
    return pd.DataFrame(rows)
fs_tr = finger_phase_stats(TR, list(np.where(suc_tr)[0]), 25.0); fs_v4 = finger_phase_stats(D_true4, list(np.where(suc_tr)[0]), -20.0)
print("door-side finger vs lever, by phase: overlap along lever (mm; finger width 21) min/5%/median | worst-moment overlap 5% | finger inner face behind lever centre plane f1y | other finger f2y | finger height f1z | finger gap")
for ph_ in fs_tr.phase.unique():
    a_ = fs_tr[fs_tr.phase == ph_]; b_ = fs_v4[fs_v4.phase == ph_]
    print(f"{ph_:24s} TRAIN: {a_.overlap.min():5.1f}/{a_.overlap.quantile(.05):5.1f}/{a_.overlap.median():5.1f} | {a_.min_overlap.quantile(.05):5.1f} | f1y {a_.f1y.mean():5.1f} f2y {a_.f2y.mean():6.1f} f1z {a_.f1z.mean():6.1f} gap {a_.gap.mean():5.1f}")
    print(f"{'':24s} V4->T: {b_.overlap.min():5.1f}/{b_.overlap.quantile(.05):5.1f}/{b_.overlap.median():5.1f} | {b_.min_overlap.quantile(.05):5.1f} | f1y {b_.f1y.mean():5.1f} f2y {b_.f2y.mean():6.1f} f1z {b_.f1z.mean():6.1f} gap {b_.gap.mean():5.1f}")
# same for the actual target episodes (original policy) for reference
fs_tg = finger_phase_stats(TG, range(20), -20.0)
for ph_ in fs_tg.phase.unique():
    c_ = fs_tg[fs_tg.phase == ph_]; print(f"TARGET recorded (orig policy) {ph_:24s} n_eps={len(c_):2d}: overlap min/median {c_.overlap.min():6.1f}/{c_.overlap.median():6.1f} | f1y {c_.f1y.mean():5.1f} f2y {c_.f2y.mean():6.1f} gap {c_.gap.mean():5.1f}")
```