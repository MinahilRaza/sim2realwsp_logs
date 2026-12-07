HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 28 settles two things. First, with joint inputs restored exactly, the residual is about 3 mm/step whether I use the exact or the linearised shift, so the yaw linearisation is not a practical limitation; the joint-angle pathway is what matters. Second, the composite virtual-hand edit (T6c) is the best so far: near approach attractor -44.4 mm with residual 7.2 mm/step and gripper bias -0.09; turn -40.9 mm and 7.7; pull residual 6.4. The handle-inputs-only edit gives residuals of 15-20 mm/step and gripper biases of 0.5-0.8. Before settling, I want to understand the approach manoeuvre physically, because it sets how precise the along-lever shift must be: do the open fingers get around the lever by passing its free end, or by coming down from above? I will track the door-side finger in the handle frame through the approach in successful training episodes and record where along the lever it is when it crosses the lever's front face, and do the same for the target episodes.

```python
def finger_tracks(D, i):
    o = D['obs'][i]; ts = np.arange(500)
    Rw = handle_frames(D, i); Re = quat_to_R_batch(o[:, 52:56])
    origin = o[:, 49:52] - 0.097 * Re[:, :, 2]
    A = np.einsum('tji,tjk->tik', Rw, Re); off = np.einsum('tji,tj->ti', Rw, origin - o[:, 3:6])
    # finger 1 inner-face centre near the tip (z=0.097 along approach axis) and finger 2
    f1 = off + np.einsum('tik,tk->ti', A, np.c_[np.zeros(500), o[:, 60], np.full(500, 0.097)])
    f2 = off + np.einsum('tik,tk->ti', A, np.c_[np.zeros(500), o[:, 61], np.full(500, 0.097)])
    xdir = A[:, :, 0]                      # finger width direction in handle frame
    return f1, f2, xdir, A
def crossing_stats(D, n, tip_x):
    rows = []
    for i in range(n):
        f1, f2, xdir, A = finger_tracks(D, i); o = D['obs'][i]
        # first time finger-1 inner face is behind the lever front face (y > -0.010) while within lever height (|z| < 0.03)
        m = (f1[:, 1] > -0.010) & (np.abs(f1[:, 2]) < 0.035)
        if not m.any(): rows.append(dict(ep=i, t=np.nan)); continue
        t = int(np.argmax(m))
        rows.append(dict(ep=i, t=t, succ=int(D['success'][i]), f1x=f1[t, 0] * 1000, f1y=f1[t, 1] * 1000, f1z=f1[t, 2] * 1000, f1x_minus_tip=(f1[t, 0] - tip_x) * 1000,
                         f1_halfwidth_x=abs(xdir[t, 0]) * 10.5, gap=(o[t, 60] - o[t, 61]) * 1000, q=o[t, 13],
                         f1x_later=f1[min(t + 15, 499), 0] * 1000, f1y_later=f1[min(t + 15, 499), 1] * 1000))
    return pd.DataFrame(rows)
cs_tr = crossing_stats(TR, 100, 0.025); cs_tg = crossing_stats(TG, 20, -0.020)
print('TRAIN (nominal tip at +25 mm): moment the door-side finger first gets behind the lever front face')
print(cs_tr[cs_tr.succ == 1][['t', 'f1x', 'f1y', 'f1z', 'f1x_minus_tip', 'gap', 'q', 'f1x_later', 'f1y_later']].describe().loc[['mean', 'std', 'min', '25%', '50%', '75%', 'max']].round(1))
print('\nfraction of successful train episodes where finger centre is beyond the tip at crossing (f1x_minus_tip > 0): %.2f ; > -10.5mm (finger edge beyond tip): %.2f' % (
    (cs_tr[cs_tr.succ == 1].f1x_minus_tip > 0).mean(), (cs_tr[cs_tr.succ == 1].f1x_minus_tip > -10.5).mean()))
print('\nTARGET (short tip at -20 mm):')
print(cs_tg[['ep', 't', 'succ', 'f1x', 'f1y', 'f1z', 'f1x_minus_tip', 'gap', 'q', 'f1x_later', 'f1y_later']].round(1).to_string(index=False))
```