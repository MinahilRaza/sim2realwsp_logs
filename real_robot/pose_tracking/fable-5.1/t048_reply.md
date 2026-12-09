HYPOTHESIS: cause (1) velocity-feedback instability (fixed by B); cause (2) the policy's static error feedback is too weak with the body frozen, especially for far-forward goals where it was trained to pitch/lower the body (goal 0: saturated pitch-down command; the arm response to the x-error is split between el0/wr0 and the clipped wrist roll), leaving 3–7 cm offsets

B+e1.5 is saved as the current best (faster reach, same overshoot, 1 cm more holding margin). With budget left, I probe whether cause (2) for goal 0 can be addressed by a stronger but still global gain on the forward error component only (err5_x ×2.5 or ×3 with y,z ×1.5): in the surrogate I check goal 0's final distance, the other goals, and stability (latency 1 and 3). Confirmation: goal 0 settles below ~0.045 m with no speed violations and no degradation elsewhere; otherwise I keep B+e1.5 and report goal 0 as a limitation of the policy with the body frozen (it also fails in the training environment).

```python
def scale_err5_xyz(W0base, kx, ky, kz):
    W0n = W0base.copy()
    for kf in range(6):
        c = e5_cols[kf]; W0n[:, c[0]] *= kx; W0n[:, c[1]] *= ky; W0n[:, c[2]] *= kz
    return W0n
cands4 = {'x2.5': with_W0(scale_err5_xyz(W0_B, 2.5, 1.5, 1.5)), 'x3.0': with_W0(scale_err5_xyz(W0_B, 3.0, 1.5, 1.5)), 'all2.0': with_W0(scale_err5(W0_B, 2.0))}
inits_g0 = [target_init(e) for e in [0,4,8,12,16]] + [train_init(0)] + [target_init(e) for e in [1,2,3]] + [train_init(e) for e in range(3,100,9)]
t0=time.time()
for name, Wn in cands4.items():
    for lat in [1,3]:
        rb = run_batch(Wn, inits_g0, plant='real', latency=lat); d = rb['dist'][-50:].mean(0); s=rb['success']; sp = rb['spd'][-50:].max(0)
        print(f"{name} lat{lat}: goal0 final d {np.round(d[:6],3)} | g1-3 {np.round(d[6:9],3)} | train-inits succ {s[9:].sum()}/{len(s)-9} (d90 {np.percentile(d[9:],90):.3f}) | #spd>0.2 {(sp>0.2).sum()}")
print("time %.0fs" % (time.time()-t0))
```