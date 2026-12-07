HYPOTHESIS: The target environment makes the handle or door mechanically harder to move (stiffer handle spring or heavier door), so the policy's push on the handle stalls at about 0.9 rad instead of 1.57 rad and the latch never releases; this is not yet verified.

The first run shows target success of 2/20 against 94/100 in training. In most failed target episodes the handle only reaches about 0.75-1.08 rad (training reaches 1.57) and the door hinge barely moves (max about 0.02-0.04 rad). The gripper does reach the handle in both environments, with minimum distance around 2 cm in target against 1 cm in training. So the failure is in the turning phase, not the reach. I will now look at matched time series of handle angle, hinge angle, distance, actions and joint states, to see when the trajectories diverge and whether the first divergence is in observations (sensor shift) or in response to the same actions (dynamics). If observations at step 0 already differ, that points to a sensor change; if they only diverge after contact, that points to handle or door dynamics.

```python
sl = OBS_FIELDS
def series(d, i):
    o = d['obs'][i]
    return dict(hinge=o[:, 6], handle=o[:, 13], d=np.linalg.norm(o[:, 10:13], axis=-1),
                h2e=o[:, 10:13], eef=o[:, 49:52], jp=o[:, 14:21], jv=o[:, 35:42], grip=o[:, 60:62], act=d['actions'][i])

# initial observation differences between matched episodes
d0 = tg['obs'][:, 0, :] - tr['obs'][:20, 0, :]
print('max abs initial obs diff per field (matched episodes):')
for k, s in sl.items():
    print(f'  {k:18s} {np.abs(d0[:, s]).max():.5f}')

# when do trajectories diverge?
for i in [0, 2, 3, 6, 19]:
    a = series(tr, i); b = series(tg, i)
    dobs = np.abs(tg['obs'][i] - tr['obs'][i]).max(axis=1)
    dact = np.abs(b['act'] - a['act']).max(axis=1)
    first = np.argmax(dobs > 1e-3)
    print(f'\nep {i}: first step obs diff>1e-3: {first}, first act diff>1e-3: {np.argmax(dact > 1e-3)}')
    print(' t   tr_d   tg_d  tr_handle tg_handle tr_hinge tg_hinge  tr_grip tg_grip  tr_a7 tg_a7')
    for t in list(range(0, 100, 10)) + list(range(100, 500, 40)):
        print(f'{t:3d} {a["d"][t]:6.3f} {b["d"][t]:6.3f} {a["handle"][t]:8.3f} {b["handle"][t]:8.3f} {a["hinge"][t]:8.3f} {b["hinge"][t]:8.3f}'
              f' {a["grip"][t,0]:7.4f} {b["grip"][t,0]:7.4f} {a["act"][t,7]:6.2f} {b["act"][t,7]:6.2f}')
```