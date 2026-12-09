HYPOTHESIS: cause (1) velocity-feedback instability, fixed by low-passing (B) or down-scaling (A) the velocity readout; cause (2) weak static error feedback near the goal leaves 3–7 cm offsets (goal 0 unrecoverable by moderate re-weighting because its error response is routed into the clipped wrist roll)

The batched surrogate reproduces the single-rollout results exactly and runs 50 rollouts in 40 s; under the real-plant model the original policy succeeds in only 5/50 training-goal situations, consistent with the robot's 0/20. I now evaluate the original policy and candidate B on a broad set (all 20 target initial states + 50 training initial states covering many goals and start poses) under the real-plant model with latency 1, recording success, final distance and final speed. Confirmation: B raises the real-plant success from ~10% to the level of the sim-like behaviour (≈ 80–90%, the residual failures being goal 0 and marginal-offset goals), with calm final speeds.

```python
inits_eval = [target_init(e) for e in range(20)] + [train_init(e) for e in range(0,100,2)]
labels_eval = [f"tg{e}(g{tg['goal_id'][e]})" for e in range(20)] + [f"tr{e}" for e in range(0,100,2)]
def report(name, rb):
    s = rb['success']; d = rb['dist'][-50:].mean(0); sp = rb['spd'][-50:].mean(0); spmax = rb['spd'][-50:].max(0)
    tgt = slice(0,20); trn = slice(20,None)
    print(f"{name:10s} TARGET inits: succ {s[tgt].sum()}/20 (g1-3: {s[tgt][np.array([tg['goal_id'][e]!=0 for e in range(20)])].sum()}/15) final d {d[tgt].mean():.3f} spd {sp[tgt].mean():.2f} | "
          f"TRAIN inits: succ {s[trn].sum()}/{len(s[trn])} final d {np.median(d[trn]):.3f} (90% {np.percentile(d[trn],90):.3f}) spd {sp[trn].mean():.2f} max-spd>0.2: {(spmax[trn]>0.2).sum()}")
    return s
t0=time.time()
res_orig = run_batch(cands['orig'], inits_eval, plant='real', latency=1); s_orig = report('orig', res_orig)
res_B = run_batch(cands['B'], inits_eval, plant='real', latency=1); s_B = report('B', res_B)
print("time %.0fs" % (time.time()-t0))
print("B failures:", [labels_eval[i] + f"(d={res_B['dist'][-50:,i].mean():.3f},sp={res_B['spd'][-50:,i].max():.2f})" for i in np.where(~s_B)[0]])
```