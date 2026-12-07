HYPOTHESIS: the cube is about three times heavier in the target environment; the policy's grasps are often sloppy (a finger landing on the cube because of sideways misalignment during the final descent), and in training the light cube gets nudged or shaken free so the sloppiness is forgiven, whereas the heavy cube stalls, jams or slips.

With full windows the equilibrium model is tight: every hold sits within 0.5 mm of where the policy's vertical drive equals the load (0.05 in the target, 0.02 in training). Resetting the tilt, in-hand offset or opening readings moves the set-point by under 1 mm. So the droop is not a set-point shift – it is the cube physically rotating and sliding in the fingers (3.7 of the 6.5 mm in episode 1), plus about 2–3 mm of arm sag. A notable finding is that the target hold actions alternate sign every step with autocorrelation exactly -1 (a period-2 chatter), against a noisier jitter in training. The remaining question is the origin of the stall and jam grasps. In episodes 6, 16 and 18 the gripper was about 14 mm off sideways when it reached cube-top level. I will test this across all 120 episodes: record the sideways offset (in the finger-opening direction, taken from the gripper orientation) when the gripper first comes within 30 mm above the cube centre, and relate it to whether the cube gets knocked (tilt above 10°) or the first lift is delayed. If large offsets predict trouble in training too, then misaligned descent is the upstream cause and the heavy cube only removes the forgiveness.

```python
def quat_to_R(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R

# gripper frame axes in world at typical grasp time (train, t=90)
R = quat_to_R(To[:, 90, 48:52])
print('eef_quat frame axes in world (mean over train eps at t=90):'); print(R.mean(0).round(2))
Rs = quat_to_R(To[:, 90, 52:56])
print('eef_quat_site frame axes:'); print(Rs.mean(0).round(2))

# finger axis empirically: when closing on the cube, which world direction do the fingers span? use yaw of gripper about z
# yaw of the hand: angle of the gripper frame x-axis and y-axis projected on the table
print('yaw of site x-axis (deg) across eps at t=90: mean %.1f sd %.1f' % (np.degrees(np.arctan2(Rs[:, 1, 0], Rs[:, 0, 0])).mean(), np.degrees(np.arctan2(Rs[:, 1, 0], Rs[:, 0, 0])).std()))
print('yaw of site y-axis (deg) across eps at t=90: mean %.1f sd %.1f' % (np.degrees(np.arctan2(Rs[:, 1, 1], Rs[:, 0, 1])).mean(), np.degrees(np.arctan2(Rs[:, 1, 1], Rs[:, 0, 1])).std()))

rows = []
for nm, O, A, S in (('train', To, Ta, Ts), ('target', Go, Ga, Gs)):
    for i in range(O.shape[0]):
        gz = O[i, :, 9]
        ts_ = np.argmax(gz > -0.030) if (gz > -0.030).any() else -1
        if ts_ < 0: continue
        g = O[i, ts_, 7:10]
        Rg = quat_to_R(O[i, ts_, 52:56])
        loc = Rg.T @ g                    # cube offset in gripper (site) frame
        win = slice(ts_, min(ts_ + 40, 500))
        rows.append(dict(env=nm, ep=i, t=ts_, gx=g[0] * 1000, gy=g[1] * 1000, lx=loc[0] * 1000, ly=loc[1] * 1000, lz=loc[2] * 1000,
                         tiltmax=tilt_deg(O[i, win]).max(), tlift=first_true(S[i] > 0), succ=int(S[i, -1]),
                         openmin=opening(O[i, ts_:ts_ + 25]).min(), a7pos=first_true(A[i, 40:, 7] > 0) + 40))
D = pd.DataFrame(rows)
D['knocked'] = D.tiltmax > 10
D['late'] = (D.tlift < 0) | (D.tlift > 120)
print(D[D.env == 'target'].round(1).to_string())
for env in ('train', 'target'):
    d = D[D.env == env]
    print(f'\n{env}: n={len(d)}  knocked {d.knocked.mean():.2f}  late-or-never lift {d.late.mean():.2f}')
    for col in ('gx', 'gy', 'lx', 'ly'):
        ab = d[col].abs()
        bins = [0, 4, 8, 12, 16, 40]
        out = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (ab >= lo) & (ab < hi)
            out.append(f'[{lo},{hi}) n={m.sum():3d} knocked {d.knocked[m].mean() if m.sum() else float("nan"):.2f} late {d.late[m].mean() if m.sum() else float("nan"):.2f}')
        print(f'  |{col}| mm: ' + ' | '.join(out))
```