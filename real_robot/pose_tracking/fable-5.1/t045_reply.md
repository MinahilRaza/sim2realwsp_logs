HYPOTHESIS: cause (1) velocity-feedback instability — the policy's high-pass readout of joint/fingertip velocity (4.6 Hz gain 1.5–2.5x its 1 Hz gain) closed through the SDK follower's extra lag; edit B (6-frame moving-average readout) cuts the 4.6 Hz gain 2–4x while preserving the slow damping/lead; cause (2) weak static error feedback leaves 3–7 cm offsets

The frequency analysis confirms B does precisely the intended thing (e.g. tip_vel_z pathway: 0.90 → 0.32 at 4.6 Hz, 0.56 → 0.55 at 1 Hz), A cuts both bands 4x, and all three have identical approach metrics (reach 90%, overshoot ~0.049 m, smooth actions); I will keep B as the primary fix since it changes only what the policy reads at high frequency. For cause (2) I now test adding a moderate error-gain increase (err5 input columns ×1.3 and ×1.5 on top of B) on the full real-plant evaluation set (latency 1), looking at success, the distribution of final distances (margin to 0.05 m) and any speed violations. Confirmation: final distances shrink (90th percentile of training-init final distance well below 0.045) with no new oscillation; if speed violations appear, the error gain stays at 1.

```python
cands3 = {'B+e1.3': with_W0(scale_err5(W0_B,1.3)), 'B+e1.5': with_W0(scale_err5(W0_B,1.5))}
t0=time.time()
res3 = {}
for name, Wn in cands3.items():
    rb = run_batch(Wn, inits_eval, plant='real', latency=1); res3[name]=rb; s = report(name, rb)
    d = rb['dist'][-50:].mean(0)
    print(f"   final d target goals1-3: {np.round(d[:20][np.array([tg['goal_id'][e]!=0 for e in range(20)])],3)}")
    print(f"   failures: {[labels_eval[i] + f'(d={d[i]:.3f},sp={rb[chr(115)+chr(112)+chr(100)][-50:,i].max():.2f})' for i in np.where(~s)[0]]}")
print("time %.0fs" % (time.time()-t0))
dB = res_B['dist'][-50:].mean(0); print("B final d target g1-3:", np.round(dB[:20][np.array([tg['goal_id'][e]!=0 for e in range(20)])],3))
print("B train-init final d percentiles 50/75/90:", np.round(np.percentile(dB[20:],[50,75,90]),3))
for name, rb in res3.items(): print(name, "train-init final d percentiles 50/75/90:", np.round(np.percentile(rb['dist'][-50:].mean(0)[20:],[50,75,90]),3))
```