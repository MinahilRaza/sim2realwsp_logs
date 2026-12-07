HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel-based feedback and gripper timing, and target failures arise from a mix of closing above the carton and lateral misalignment when the fingers come down. The exact mix per episode is not established.

The closure proxy (where the hand is when the fingers first reach 55 mm) does not separate recorded outcomes. In target, 62% success with a "good" proxy vs 50% with a "bad" one, and several successes (eps 6, 11, 12, 14, 15) first hit 55 mm at rel z 10–13 cm, then reopened and retried. So a narrow first pulse is often recoverable, and my arrival-probe metric overstates its importance. The probe's ranking of candidates therefore needs a better-grounded outcome definition. I will read the full pre-grasp history of four target-specific failures that do not fit the "closed too high" story (eps 1, 10, 16, 18): a7, opening, rel z, lateral offset, tilt, contact and arm speed every 6 steps. If they share a pattern, such as repeated pulse-and-retry cycles while the hand hovers or a finger landing on the carton from a 3 cm lateral offset, that defines the real failure criterion to score candidates against.

```python
def full_trace(obs, act, ph, e, t_from, t_to, stride=6):
    op = opening(obs[e]); relz = (obs[e, :, 51] - obs[e, :, 9]) * 100
    lat = np.linalg.norm(obs[e, :, 49:51] - obs[e, :, 7:9], axis=1) * 100
    rows = []
    for t in range(t_from, t_to, stride):
        rows.append([t, act[e, t, 7], (act[e, t:t+stride, 7] > 0).mean(), op[t], op[t:t+stride].min(), relz[t], lat[t], tiltdeg(obs[e, t]),
                     ph[e, t, 1], np.linalg.norm(obs[e, t, 35:42]), obs[e, t, 9] * 100])
    return np.array(rows)
print('cols: t a7 fracpos open minopen relz lat tilt grasp |vel| milk_z(cm)')
for e, (a_, b_) in [(1, (100, 250)), (10, (30, 180)), (16, (30, 110)), (18, (90, 320))]:
    print('TARGET ep', e); print(np.round(full_trace(obs_tg, act_tg, ph_tg, e, a_, b_), 2))
```