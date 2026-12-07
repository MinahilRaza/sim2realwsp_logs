HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's approach is one fixed diagonal motion timed for the training geometry, so from the same home pose it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; its absolute hold height also leaves a thinner lift margin.

Run 54 confirmed component B and exposed a serious side effect of component A. For B: robot1 is the height regulator (its intended vertical motion falls about 4 mm/step per 1.4 cm of height), and under B its zero crossing in the target moves up by about 2.5 cm, as intended, with grippers staying closed and training hold states essentially unchanged (size signal about -0.06 there, 0.92 in the target hold). For A: in hold states the phase projection is not flat in height. With A+B, robot0's intended upward push in training hold states goes 8.0, 12.3, 16.5, 21.6, 26.2 mm/step as the system is raised from -1.4 to +4.2 cm, against 22.0, 17.1, 15.9, 15.2, 16.5 originally. That means it pushes up less when the pot is lower, an anti-restoring term that could let the pot sag during the lift or hold. This must be removed before A can be used. This run measures how the projection depends on system height in grasped states, both synthetically (hold states raised or lowered) and in the recorded lift and hold steps binned by pot height. If the recorded data show the same slope, the direction must be orthogonalised against the height displacement of grasped states. If only the synthetic states show it, the effect is an artefact of off-distribution states and matters less.

```python
phi_c2 = lambda o, Wx=W_orig: (Hf(o, Wx) - mref_c2) @ d_n
print('synthetic: hold states raised/lowered as a whole, projection on d_n (median, p5, p95)')
for lab, oh_, Wl in (('TRAIN hold (orig weights)', oh_r, W_orig), ('TARGET hold (orig weights)', oh_t, W_orig), ('TARGET hold (B weights)', oh_t, W_B)):
    line = f'  {lab:28s}: '
    for dz in (-0.042, -0.028, -0.014, 0.0, 0.014, 0.028, 0.042):
        o = raise_system(oh_, dz) if dz != 0 else oh_.astype(float)
        p_ = phi_c2(o, Wl); line += f'{dz*100:+.1f}cm {np.median(p_):+.2f} ({np.percentile(p_, 5):+.2f},{np.percentile(p_, 95):+.2f}) '
    print(line)
print('recorded: projection vs pot-bottom height, steps with both handles grasped')
def by_height(lab, obs, phases, Wl, b):
    gboth = phases[:, :, 2].astype(bool) & phases[:, :, 3].astype(bool)
    hgt = (obs[:, :, 2] - b - 0.8) * 100
    P_ = phi_c2(obs, Wl).reshape(obs.shape[:2])
    line = f'  {lab:28s}: '
    for lo_, hi_ in ((-1, 1), (1, 3), (3, 6), (6, 9), (9, 11), (11, 13), (13, 15), (15, 30)):
        m_ = gboth & (hgt >= lo_) & (hgt < hi_)
        line += f'[{lo_},{hi_})cm n={m_.sum()} {np.median(P_[m_]) if m_.any() else np.nan:+.2f} ' 
    print(line)
    return P_
Ptr_ = by_height('TRAIN recorded (orig)', obs_tr, tr['phases'], W_orig, 0.07)
_ = by_height('TARGET recorded (orig)', obs_tg, tg['phases'], W_orig, 0.084)
_ = by_height('TARGET recorded (B)', obs_tg, tg['phases'], W_B, 0.084)
# which part of the raise matters: pot only / robots only (train hold states)
for lab, f_ in (('pot+handles only -2.8cm', lambda o: (lambda q: (q.__setitem__((..., 2), q[..., 2] - 0.028), q.__setitem__((..., 9), q[..., 9] - 0.028), q.__setitem__((..., 12), q[..., 12] - 0.028), q)[-1])(o.copy().astype(float))),
                ('robots only -2.8cm (g2h changes)', lambda o: move_robot(move_robot(o.astype(float), 0, np.array([0, 0, -0.028])), 1, np.array([0, 0, -0.028])))):
    o = f_(oh_r)
    if lab.startswith('pot'):
        o[..., 15] -= 0.028; o[..., 18] -= 0.028
    print(f'  TRAIN hold, {lab}: projection median {np.median(phi_c2(o)):+.2f}')
```