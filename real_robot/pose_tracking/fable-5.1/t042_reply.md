HYPOTHESIS: cause (1) velocity-feedback instability (policy's high-pass velocity readout + SDK follower lag), fixed by low-passing or down-scaling the velocity readout; cause (2) weak static error feedback leaves 3–7 cm offsets (goal 0 and one unreachable training goal remain failures)

A0.25, B and C0.5 give identical success on the real-plant surrogate (15/20 target, 48/50 train; the two train failures are goal 0 and tr38, which also failed in the recorded training rollout at 0.237 m). To choose between them I test robustness to plant variations the robot may show: longer command latency (2 and 3 steps), a slower follower (duration 0.3 s) and unit velocity gain, on the 20 target inits + 25 training inits. Confirmation: the candidate that keeps success and calm speeds across these variations is the more robust fix; a candidate that becomes oscillatory at latency 3 would be rejected.

```python
inits_rob = [target_init(e) for e in range(20)] + [train_init(e) for e in range(1,100,4)]
def report2(name, rb, nt=20):
    s = rb['success']; sp = rb['spd'][-50:].max(0); d = rb['dist'][-50:].mean(0)
    return f"{name:10s} target {s[:nt].sum()}/{nt} (g1-3 {s[:nt][np.array([tg['goal_id'][e]!=0 for e in range(nt)])].sum()}/15) train {s[nt:].sum()}/{len(s)-nt} | #max-spd>0.2: {(sp>0.2).sum()} | median final d train {np.median(d[nt:]):.3f}"
t0=time.time()
for name in ['B','A0.25','C0.5']:
    rb = run_batch(cands[name], inits_rob, plant='real', latency=3); print(report2(name+' lat3', rb))
print("time %.0fs" % (time.time()-t0))
```