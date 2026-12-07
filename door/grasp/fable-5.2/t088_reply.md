HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 jams on the handle face while the policy, reading gripper opening mostly from finger 1, keeps pushing forward (eps 5, 14) and later under-commands the pull because finger 1 reads "closed on nothing" (ep 1).

Run 87 confirms that Q3 reacts at the onset of both recorded jam failures. In ep14 the finger stalls at 0.0296 from step 51 and Q3's depth command flips from -1.32 to +1.60 at step 52. In ep5 it flips from -1.35 to +1.80 at step 45. In both cases the gripper command becomes a firm -1 instead of the dithering near zero that the original shows.

The ep14 trace also explains the failure. The blocked arm keeps pushing for 60 steps, the half-open finger presses the handle down (hq rises to 0.37), and when the finger finally frees at step 111 the gripper is already beside a turned handle, where it stays for the rest of the episode. Relief at onset prevents that sequence.

What is still left to the baseline is the "pinned" class (finger 0 held fully closed; target eps 7 and 9, of which ep9 succeeds with only 3 steps to spare). This run measures the geometry of pinned states in the gripper frame and compares it with the frictional jams and with the entry corridor of successful episodes. If pinned states sit inside the lateral window where open fingers enter, the same depth relief would be justified for them. If they sit well outside it, the handle is beside the gripper and keeping the baseline behaviour there remains the safer choice.

```python
import numpy as np
def quat_to_R(q):  # q = (x, y, z, w), returns rotation matrices [..., 3, 3] (columns = local axes in world)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R
def local_handle(obs):  # handle position relative to the grip site, in the eef frame, mm
    R = quat_to_R(obs[..., 52:56])
    return np.einsum('...ji,...j->...i', R, obs[..., 10:13]) * 1000
hl_tg, hl_tr = local_handle(otg), local_handle(otr)
# sanity: during approach the dominant component should shrink to ~0 at grasp
for nm, hl, obs in [('train', hl_tr, otr), ('target', hl_tg, otg)]:
    print(nm, 'local handle offset (x depth, y finger axis, z along handle), median over episodes: t=0', np.round(np.median(hl[:, 0], 0), 1),
          ' t=30', np.round(np.median(hl[:, 30], 0), 1), ' t=60', np.round(np.median(hl[:, 60], 0), 1), ' hold (hinge>.3)', np.round(np.median(hl[obs[:, :, 6] > 0.3], 0), 1))

# entry corridor of successful episodes: lateral/along offsets when the handle is 25-45 mm deep and both fingers nearly open
def corridor(hl, obs, succ):
    s = succ.astype(bool)
    m = (np.abs(obs[:, :, 13]) < 0.15) & (obs[:, :, 6] < 0.02) & (np.abs(hl[:, :, 0]) > 25) & (np.abs(hl[:, :, 0]) < 45) & s[:, None]
    return m
for nm, hl, obs, succ in [('train', hl_tr, otr, tr['success']), ('target', hl_tg, otg, tg['success'])]:
    m = corridor(hl, obs, succ)
    print('%s successes, handle 25-45 mm deep before turning: y q02 %.1f q50 %.1f q98 %.1f | z q02 %.1f q50 %.1f q98 %.1f (n %d)'
          % (nm, *np.quantile(hl[m][:, 1], [0.02, 0.5, 0.98]), *np.quantile(hl[m][:, 2], [0.02, 0.5, 0.98]), m.sum()))

def show(nm, hl, obs, e, steps):
    print('  %s ep %d' % (nm, e))
    for t in steps:
        print('    t %3d: f0 %+.4f f1 %+.4f | local handle offset x %6.1f y %6.1f z %6.1f mm | hq %+.2f hinge %.3f'
              % (t, obs[e, t, 60], obs[e, t, 61], hl[e, t, 0], hl[e, t, 1], hl[e, t, 2], obs[e, t, 13], obs[e, t, 6]))
print('\nPINNED cases (finger 0 held closed):')
show('target', hl_tg, otg, 7, [34, 40, 50, 70, 85, 90, 100, 110])
show('target', hl_tg, otg, 9, [36, 45, 60, 120, 240, 340, 350, 360])
show('train', hl_tr, otr, 9, [40, 60, 100, 113, 120, 200, 499])
show('train', hl_tr, otr, 56, [40, 55, 59, 65, 100, 200, 499])
print('\nFRICTIONAL jams (finger 0 part open):')
show('target', hl_tg, otg, 5, [42, 45, 60, 200, 499])
show('target', hl_tg, otg, 14, [48, 52, 80, 105, 111, 130])
show('train', hl_tr, otr, 11, [50, 54, 60, 72, 80])
print('\nreference: successful entries')
show('target', hl_tg, otg, 0, [34, 40, 46, 52, 60])
show('target', hl_tg, otg, 6, [38, 42, 50, 56, 60, 66])
```