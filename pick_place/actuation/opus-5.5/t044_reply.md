HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff, so the hand descends about half as fast while the gripper closes at its normal speed. The fingers narrow below the carton width before they are around it and push or topple the carton (pre-grasp tilt >20°: 35% target vs 11% train).

The last check was flawed: the gripper starts half-open (~42 mm at home), so "opening < 75 mm" fired at step 0 in every episode. The one useful number it gave is the share of episodes where the carton tilted more than 20° before grasp: 35% in target vs 11% in train. I will redefine closing onset as the first step after the pre-grasp peak opening where the opening falls 5 mm below that peak. I'll then compare train and target on rel z and descent speed at onset, rel z when the opening reaches 55 mm, and lateral offset. If target onsets occur at similar rel z but the hand is much higher (and slower) by the time the fingers reach 55 mm, the slow-descent timing explanation holds. If target onsets start at larger rel z, the policy's close trigger itself fires early.

```python
def close_stats2(obs, ph, n):
    out = []
    for e in range(n):
        op = opening(obs[e]); relz = (obs[e, :, 51] - obs[e, :, 9]) * 100
        lat = np.linalg.norm(obs[e, :, 49:51] - obs[e, :, 7:9], axis=1) * 100
        vz = np.gradient(obs[e, :, 51]) * 100
        tl = tiltdeg(obs[e])
        g = np.where(ph[e, :, 1])[0]; g0 = g[0] if len(g) else None
        # end of window: first grasp, or first time tilt > 20 deg, else 300
        tt = np.where(tl > 20)[0]
        end = min([v for v in [g0, tt[0] if len(tt) else None, 300] if v is not None])
        pk = int(np.argmax(op[:end + 1]))
        on = np.where(op[pk:end + 1] < op[pk] - 5)[0]
        if len(on) == 0:
            out.append([e, end, pk, op[pk]] + [np.nan] * 6); continue
        t0 = pk + on[0]
        n55 = np.where(op[t0:end + 1] < 55)[0]
        t55 = t0 + n55[0] if len(n55) else -1
        out.append([e, end, pk, op[pk], t0, relz[t0], lat[t0], vz[max(t0 - 5, 0):t0 + 1].mean(),
                    relz[t55] if t55 >= 0 else np.nan, (t55 - t0) if t55 >= 0 else np.nan])
    return np.array(out, float)
c2_tr = close_stats2(obs_tr, ph_tr, 100); c2_tg = close_stats2(obs_tg, ph_tg, 20)
print(['ep', 'end', 'peak_t', 'peak_open', 'onset_t', 'relz_on', 'lat_on', 'vz_on(cm/step)', 'relz_at55', 'steps_on_to_55'])
tilt_tg = np.array([tiltdeg(obs_tg[e]).max() for e in range(20)]); tilt_tr = np.array([tiltdeg(obs_tr[e]).max() for e in range(100)])
print('target:\n', np.c_[c2_tg, tilt_tg, tg['success']])
print('train first 20:\n', np.c_[c2_tr[:20], tilt_tr[:20], tr['success'][:20]])
for nm_, cs in [('train', c2_tr), ('target', c2_tg)]:
    print(nm_, 'median: relz_on %.2f lat_on %.2f vz_on %.3f relz_at55 %.2f steps_on_to_55 %.1f' % tuple(np.nanmedian(cs[:, k]) for k in [5, 6, 7, 8, 9]))
```