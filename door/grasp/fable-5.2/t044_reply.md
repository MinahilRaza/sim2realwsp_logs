HYPOTHESIS: The target gripper is weak (finger speed capped near 0.05 m/s versus 0.157 in training), so finger 0 lags or stalls on the handle while the policy, which reads opening almost only from finger 1, believes the gripper is open and keeps pushing, and later under-commands the pull.

The saved weights decompose exactly as the notes say: every layer-0 unit's finger-1 weight is scaled by 0.71, with the removed 0.29 moved to the mirrored finger-0 input and bias (error below 1e-16). Unit 61 is a repurposed unit reading only hinge angle, handle angle and the two fingers. The helper functions and cached arrays from earlier runs are still in the kernel. The key remaining uncertainty is physical: the edit makes the arm back off during a lag, and that only helps if backing off actually frees finger 0. The recorded target episodes can test this, because in episodes 7, 9, 14, 6 and 16 the lag did eventually resolve. I will trace finger 0, its velocity, the handle position in the gripper frame and the distance around the release step in those episodes, and compare with ep5 where it never resolved. If release coincides with the gripper moving away from the handle (depth or distance increasing), the retreat mechanism is supported by data; if finger 0 frees itself while still pressed in, the mechanism is less certain.

```python
import inspect
for fn in ['h_local', 'adv_rate', 'pull_rate', 'reread_weights', 'build_gate2', 'local_disp']:
    try:
        src = inspect.getsource(globals()[fn])
        print(src[:1500]); print('-----')
    except Exception as ex:
        print(fn, 'source unavailable', ex)
def tr_print(e, t0, t1, step=2):
    print('target ep', e, 'success' if succ_tg[e] else 'FAIL')
    print('  t   f0     f1     v0      v1     hl_x    hl_y    hl_z   dist   hq    a7o   det  eefx   eefy   eefz')
    for t in range(t0, t1, step):
        o = Otg[e, t]
        print(' %3d %.4f %.4f %+.4f %+.4f %+.4f %+.4f %+.4f %.4f %+.3f %+.2f %.2f %.4f %.4f %.4f' % (t, o[60], o[61], o[62], o[63], HLg[e, t, 0], HLg[e, t, 1], HLg[e, t, 2], np.linalg.norm(o[10:13]), o[13], Atg[e, t, 7], det_tg[e, t], o[49], o[50], o[51]))
tr_print(7, 80, 106)
tr_print(9, 336, 362)
```