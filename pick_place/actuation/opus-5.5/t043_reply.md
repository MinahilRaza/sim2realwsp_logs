HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff, so the hand descends about half as fast while the sign-integrating gripper closes at its normal speed. The fingers therefore narrow below the 5 cm carton width before they are around it, and the carton is pushed or toppled.

The summaries show that in my data-fitted loop probe no candidate removes the narrow-arrival episodes. The original policy has 10/20 target-plant arrivals with opening < 60 mm. A (joint_vel ×1.4) has 8/20, A2 is similar, and B (joint outputs ×2) is no better than the original. The last traces suggest a timing mismatch rather than only a misread velocity cue: in ep 9 the gripper starts closing at rel z ≈ 10 cm, but the hand descends only about 0.12 cm/step, so the fingers are at 45 mm while still above the carton. I will check this directly on the recorded rollouts, without the probe. For every train and target episode I will measure rel z and descent rate at closing onset, and rel z when the opening first falls below 55 mm. If target closing starts at a similar rel z but the hand is still much higher when the opening hits 55 mm, the slow-descent timing explanation is confirmed. If target closing starts at a clearly higher rel z, the policy's closing trigger itself is shifted, which supports the input-cue explanation instead.

```python
print(inspect.getsource(make_edit)[:1500])
def opening(o): return (o[..., 60] - o[..., 61]) * 1000.0
def tiltdeg(o):
    q = o[..., 10:14]
    return np.degrees(2 * np.arcsin(np.clip(np.sqrt(q[..., 0]**2 + q[..., 1]**2), 0, 1)))
def close_stats(obs, ph, n):
    out = []
    for e in range(n):
        op = opening(obs[e]); relz = (obs[e, :, 51] - obs[e, :, 9]) * 100
        lat = np.linalg.norm(obs[e, :, 49:51] - obs[e, :, 7:9], axis=1) * 100
        vz = np.gradient(obs[e, :, 51]) * 100
        tl = tiltdeg(obs[e])
        g = np.where(ph[e, :, 1])[0]; g0 = g[0] if len(g) else 500
        on = np.where(op[:g0 + 1] < 75)[0]
        if len(on) == 0:
            out.append([e, g0, np.nan] + [np.nan] * 6); continue
        t0 = on[0]
        n55 = np.where(op[t0:g0 + 1] < 55)[0]
        t55 = t0 + n55[0] if len(n55) else -1
        out.append([e, g0, t0, relz[t0], lat[t0], vz[max(t0 - 3, 0):t0 + 1].mean(),
                    relz[t55] if t55 >= 0 else np.nan, tl[:g0 + 1].max(), op[min(g0, 499)]])
    return np.array(out, float)
cs_tr = close_stats(obs_tr, ph_tr, 100); cs_tg = close_stats(obs_tg, ph_tg, 20)
cols_ = ['ep', 'grasp_t', 'onset_t', 'relz_on', 'lat_on', 'vz_on', 'relz_at55', 'maxtilt_pregrasp', 'open_at_grasp']
np.set_printoptions(suppress=True, precision=2, linewidth=160)
print(cols_)
print('target:\n', cs_tg)
print('train first 20:\n', cs_tr[:20])
for nm_, cs in [('train', cs_tr), ('target', cs_tg)]:
    print(nm_, 'median relz_on %.2f  vz_on %.3f  relz_at55 %.2f  frac reach55 before grasp %.2f  frac tilt>20 %.2f' % (
        np.nanmedian(cs[:, 3]), np.nanmedian(cs[:, 5]), np.nanmedian(cs[:, 6]), np.mean(~np.isnan(cs[:, 6])), np.mean(cs[:, 7] > 20)))
```