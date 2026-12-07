HYPOTHESIS: The target gripper's fingers are weaker and slower (force-limited at about 0.05 m/s). Contact during the approach pushes a finger shut, so the hand hovers beside the handle, and during the pull the handle levers finger 1 fully open and can slip out.

Grasp onsets look alike in both environments (d about 0.01–0.034, fingers about 0.03–0.039). The failure isn't a different closing rule; the hand never gets near enough with symmetric open fingers. A sanity check came out wrong, though: my forward pass differs from the recorded actions by up to 2.4. That is probably because `policy_forward` returns the pre-clip output while the recorded actions are clipped to [-1, 1]. Before analysing any internals I'll check this with `policy_act` and by clipping. If clipped outputs match the recorded actions to about 1e-5, the recorded data really come from this deterministic network. A larger mismatch would mean exploration noise or an observation mismatch, and I'd need to account for it in every offline check.

```python
pa_tr = np.asarray(policy_act(W, Xtr)).reshape(100,500,8)
print('policy_act vs actions train max err', np.abs(pa_tr-A).max(), ' clipped fwd err', np.abs(np.clip(out_tr,-1,1)-A).max())
pa_tg = np.asarray(policy_act(W, Xtg)).reshape(20,500,8)
print('target', np.abs(pa_tg-At).max(), np.abs(np.clip(out_tg,-1,1)-At).max())
print('per-dim max err train', np.abs(np.clip(out_tr,-1,1)-A).max(axis=(0,1)).round(5))
```