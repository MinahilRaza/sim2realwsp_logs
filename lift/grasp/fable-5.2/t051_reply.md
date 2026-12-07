HYPOTHESIS: the cube is about three times heavier in the target environment; the policy often descends while still 12–16 mm off sideways in world y (the finger-opening direction), so a finger lands on the cube; in training the light cube is knocked aside and the episode usually recovers, but with the heavy cube these contacts become stalls and jams.

The gripper's fingers open along world y, and misalignment in y predicts trouble sharply. In training, descents with |y offset| of 4–12 mm never knock the cube (0 of 43), while 12–16 mm knocks it 41% of the time (7 of 17). In the target, three of the four episodes in the 12–16 mm bin are the stall and the two jams (episodes 6, 16 and 18), and all three have a positive y offset of about +14 mm. A second, smaller group is knocked despite good y alignment (5 of 35 in training, and target episode 15). Next I want to know whether the y error at descent is a lag (proportional to the initial offset, so a stronger sideways response would shrink it) or a constant bias. I also want to know how many of the nine training failures and frozen states descend from each group, and what characterises the well-aligned-but-knocked group (cube yaw, x offset, closing time). This decides whether a sideways-alignment edit addresses the main upstream cause.

```python
rows = []
for nm, O, A, S in (('train', To, Ta, Ts), ('target', Go, Ga, Gs)):
    for i in range(O.shape[0]):
        gz = O[i, :, 9]
        ts_ = int(np.argmax(gz > -0.030))
        q = O[i, 5, 3:7]
        yaw = np.degrees(2 * np.arctan2(q[2], q[3])) % 90     # cube yaw modulo 90 deg
        yaw = min(yaw, 90 - yaw)                                # 0 = square to axes, 45 = diagonal
        win = slice(ts_, min(ts_ + 40, 500))
        rows.append(dict(env=nm, ep=i, t=ts_, gy0=O[i, 0, 8] * 1000, gx0=O[i, 0, 7] * 1000, gy=O[i, ts_, 8] * 1000, gx=O[i, ts_, 7] * 1000,
                         gy40=O[i, 40, 8] * 1000, gy60=O[i, 60, 8] * 1000, half=(O[i, 5, 2] - 0.8) * 1000, yaw=yaw,
                         tiltmax=tilt_deg(O[i, win]).max(), tlift=first_true(S[i] > 0), succ=int(S[i, -1]),
                         tilt_end=tilt_deg(O[i, -1]), open_end=opening(O[i, -1]),
                         vz=(O[i, ts_, 47] - O[i, ts_ - 3, 47]) / 3 * 1000, vy=(O[i, ts_, 46] - O[i, ts_ - 3, 46]) / 3 * 1000))
D = pd.DataFrame(rows); D['knocked'] = D.tiltmax > 10
d = D[D.env == 'train']
print('train: gy at descent: mean %.1f sd %.1f min %.1f max %.1f | initial gy0: mean %.1f sd %.1f min %.1f max %.1f' % (d.gy.mean(), d.gy.std(), d.gy.min(), d.gy.max(), d.gy0.mean(), d.gy0.std(), d.gy0.min(), d.gy0.max()))
c = np.polyfit(d.gy0, d.gy, 1); print('gy_descent = %.3f * gy0 + %.2f  (corr %.3f)' % (c[0], c[1], np.corrcoef(d.gy0, d.gy)[0, 1]))
c = np.polyfit(d.gy0, d.gy60, 1); print('gy(t=60)   = %.3f * gy0 + %.2f  (corr %.3f)' % (c[0], c[1], np.corrcoef(d.gy0, d.gy60)[0, 1]))
c = np.polyfit(d.gx0, d.gx, 1); print('gx_descent = %.3f * gx0 + %.2f  (corr %.3f)' % (c[0], c[1], np.corrcoef(d.gx0, d.gx)[0, 1]))
print('descent speed at that time mm/step: vz mean %.2f ; lateral vy mean %.2f sd %.2f' % (d.vz.mean(), d.vy.mean(), d.vy.std()))
print('\ntrain failures and knocked episodes:')
print(d[(d.succ == 0) | d.knocked].round(1).to_string())
print('\ntrain knock rate by signed gy bin:')
for lo, hi in [(-20, -8), (-8, -4), (-4, 0), (0, 4), (4, 8), (8, 12), (12, 14), (14, 16), (16, 30)]:
    m = (d.gy >= lo) & (d.gy < hi)
    print(f'  gy in [{lo:4d},{hi:3d}): n={m.sum():3d} knocked {d.knocked[m].sum():2d} fail {(d.succ[m]==0).sum():2d}')
print('\ntarget:'); print(D[D.env == 'target'][['ep', 't', 'gy0', 'gy40', 'gy60', 'gy', 'gx', 'half', 'yaw', 'tiltmax', 'tlift', 'succ']].round(1).to_string())
```