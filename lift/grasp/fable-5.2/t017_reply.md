HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy closes the gripper late relative to its own forward motion (it is still moving outward in x at about 1.2 mm per step and starts lifting before the fingers touch), so the cube ends up pinched 1-2 cm off-centre, which a light cube tolerates but a heavy cube pivots out of, and once held the heavy cube also pulls the soft hold posture down.

The last trace shows the grasp mechanics in episode 0, identical in both environments up to contact: during the descent the gripper command dithers around "open", the grip site passes the cube centre at step 90 (g2c x = 0.000, z = +0.001), the closing command becomes steady only at step 94 when the gripper is already 6 mm past the centre, the fingers need five more steps to reach the cube, and the lift starts at step 97, two steps before finger contact. The result is a grasp with the cube 1.2 cm behind the grip site. With the light cube the tilt settles near 10 degrees and holds; with the heavy cube the tilt grows and the cube drops at step 151. To see whether this is the general failure mechanism and not a property of two episodes, I will collect for every lift attempt in both data sets the cube offset in the grip at lift-off and what happened next (drop within the hold, tilt reached, final outcome). If drops and tilts are concentrated at large x offsets, and happen at smaller offsets in the target than in training, then grasp centring is the dominant factor for success and the edit should target the timing of the close and lift relative to the approach.

```python
def lift_attempts(O, A):
    """For each episode, each time cube z crosses 0.835 upward: record grasp offset and what follows."""
    rows = []
    for e in range(O.shape[0]):
        z = O[e, :, 2]
        up = np.where((z[1:] > 0.835) & (z[:-1] <= 0.835))[0] + 1
        for t in up:
            # end of this hold: first later step where z < 0.83
            later = np.where(z[t:] < 0.83)[0]
            end = t + later[0] if len(later) else 499
            dur = end - t
            o = O[e, t]
            tilt_max = tilt_deg(O[e, t:end + 1, 3:7]).max()
            rows.append(dict(ep=e, t=t, gx=o[7], gy=o[8], gz=o[9], opening=o[56] - o[57], tilt0=tilt_deg(o[3:7]),
                             dur=dur, dropped=int(end < 499), tilt_max=tilt_max, reached84=int(z[t:end + 1].max() > 0.84),
                             zend=z[min(end, 499)]))
    return pd.DataFrame(rows)

aT, aG = lift_attempts(To, Ta), lift_attempts(Go, Ga)
print('train: %d lift attempts in 100 episodes, %d dropped; target: %d attempts in 20 episodes, %d dropped' % (len(aT), aT.dropped.sum(), len(aG), aG.dropped.sum()))
print('\nTARGET attempts:'); print(aG.round(4).to_string(index=False))
print('\nTRAIN attempts that dropped:'); print(aT[aT.dropped == 1].round(4).to_string(index=False))

print('\nTRAIN: drop rate and hold duration by |g2c x| at lift-off')
aT['absx'] = aT.gx.abs(); aG['absx'] = aG.gx.abs()
for lo, hi in [(0, 0.004), (0.004, 0.008), (0.008, 0.012), (0.012, 0.016), (0.016, 0.03)]:
    mt = (aT.absx >= lo) & (aT.absx < hi); mg = (aG.absx >= lo) & (aG.absx < hi)
    print(f' |gx| in [{lo*1000:4.0f},{hi*1000:4.0f}) mm: train n={mt.sum():3d} dropped={aT[mt].dropped.sum():2d} mean max tilt {aT[mt].tilt_max.mean() if mt.sum() else float("nan"):5.1f} | target n={mg.sum():2d} dropped={aG[mg].dropped.sum():2d} mean max tilt {aG[mg].tilt_max.mean() if mg.sum() else float("nan"):5.1f}')
print('\ndistribution of g2c x at lift-off (train): mean %.4f std %.4f, pct 10/50/90: %s' % (aT.gx.mean(), aT.gx.std(), np.round(np.percentile(aT.gx, [10, 50, 90]), 4)))
print('distribution of g2c y at lift-off (train): mean %.4f std %.4f' % (aT.gy.mean(), aT.gy.std()))
print('distribution of g2c z at lift-off (train): mean %.4f std %.4f' % (aT.gz.mean(), aT.gz.std()))
```