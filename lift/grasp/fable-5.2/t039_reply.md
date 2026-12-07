HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches laterally, so far-side cubes are met with a finger on or beside them and the heavy cube then jams or stalls the grasp; pinched or dropped heavy cubes end up tilted or tipped over, a state the policy handles poorly; and held cubes sag because the hold actions are sized for the light cube.

The search found usable "holding" indicators in the second hidden layer: units 64, 125 and 191 sit beyond 0.5 on the carried side in 99.3-99.8% of carried states with little spread (standard deviation 0.05-0.09), and on the opposite side in 81-85% of on-table states; the remaining on-table cases are probably the closed-gripper moments just before lifting, which I will check when I build the payload edit. Before assembling edits I want to look at the other large loss, which affects both environments: after a drop the episode almost always fails (9 of the 10 training episodes with drops), and target episode 15 ended with the cube tipped 90 degrees and the gripper hovering closed above it. A tipped cube is geometrically almost the same object, but its orientation reading (the x and y quaternion components, normally within about 0.09 of zero) becomes several standard deviations large. I will categorise the final states of all failed episodes and test what the policy outputs in those stuck states when the tilt components of the orientation reading are neutralised, compared with the original. If the policy then opens the gripper and heads for the cube as in a fresh approach, reducing its reliance on the tilt reading is a candidate edit; I will also check what that change does in normal holds and tilted grasps.

```python
fails_T = np.where(~tr['success'].astype(bool))[0]; fails_G = np.where(~tg['success'].astype(bool))[0]
print('final state of failed episodes:')
print(' env ep | last lifted step | tilt at end | cube z | dist | opening | u (grip cmd) | mean a7 last 30 | mean |arm action| last 30 | steps since last lifted')
for nm, O, A, fl in [('train', To, Ta, fails_T), ('target', Go, Ga, fails_G)]:
    u = integ_u(A[..., 7])
    for e in fl:
        lifted = np.where(O[e, :, 2] > 0.84)[0]
        last = int(lifted[-1]) if len(lifted) else -1
        o = O[e, 499]
        print(f' {nm:6s} {e:3d} | {last:4d} | {tilt_deg(o[3:7]):5.1f} | {o[2]:.4f} | {np.linalg.norm(o[7:10]):.4f} | {o[56]-o[57]:.4f} | {u[e,499]:+.1f} | {A[e,470:,7].mean():+.2f} | {np.abs(A[e,470:,:7]).mean():.3f} | {499-last}')

# time course of tilt and gripper after the drop for the training failures: when does the policy stop trying?
def after_drop(O, A, e):
    lifted = np.where(O[e, :, 2] > 0.84)[0]
    last = int(lifted[-1])
    seg = range(last, 500, max(1, (500 - last) // 8))
    return ' | '.join(f't{t}: tilt {tilt_deg(O[e, t, 3:7]):4.1f} open {(O[e,t,56]-O[e,t,57])*1000:4.1f} d {np.linalg.norm(O[e,t,7:10])*1000:5.1f}' for t in seg)
for e in fails_T[:5]:
    print(' train ep', e, ':', after_drop(To, Ta, e))

print('\nnormalised orientation readings: obs 3,4 (quat x,y) sd %.3f %.3f ; max |normalised value| in data: %.1f %.1f' % (sd[3], sd[4], np.abs(x_all[:, 3]).max(), np.abs(x_all[:, 4]).max()))
tl = tilt_deg(ALL[:, 3:7])
print('fraction of all recorded states with tilt > 20 deg: %.4f ; > 60 deg: %.4f' % ((tl > 20).mean(), (tl > 60).mean()))
print('in training data only: tilt > 20: %.4f, > 60: %.4f' % ((tl[:50000] > 20).mean(), (tl[:50000] > 60).mean()))
```