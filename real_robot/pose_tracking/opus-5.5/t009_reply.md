HYPOTHESIS: The robot command path (10 Hz SDK trajectory commands of 0.2 s duration to an extrapolated reference, plus real-arm latency) produces different lag and tracking dynamics than training, so the policy reaches the goal but then cannot hold it: it oscillates or drifts out.

The labels show that for goals 1–3 the target rollouts reach `near` and `holding` at the same time as training (steps ~37–61), yet all fail. So the approach works, and the failure happens during the hold phase. Goal 0, near full extension, never gets within 0.05 m in either environment; training rollout 0 also fails. Next I will print, per rollout, the distance and fingertip speed (from err5 and tip_vel in the hist5 frame) over time. I will summarise the time spent in `holding`, the distance in the last part of the rollout, and the speed oscillation, for target and training rollouts 0–3. Distance staying small while speed spikes would mean oscillation around the goal. Distance creeping away would mean drift (e.g. a hold-gate release or a gravity sag).

```python
F = OBS_FIELDS
print(list(F.keys())[:50])
def series(D, e):
    L = D['length'][e]
    o = D['obs'][e,:L]
    err = o[:, F['hist5_err5']]/5 if 'hist5_err5' in F else None
    return o, L
```