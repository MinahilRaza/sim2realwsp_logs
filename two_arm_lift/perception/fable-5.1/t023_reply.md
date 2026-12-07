HYPOTHESIS: the target environment perturbs only the observed pot position (constant +0.99 cm world-x bias plus 3 mm white noise, propagated to the handle and gripper-to-handle fields); the bias makes robot0 chase an apparent lateral error whose learned response is coupled into forward/upward motion and a weaker close command, so robot0 stops too high and misses or only marginally grasps the bar.

The training grasp statistics confirm the tolerance is asymmetric in height: closes with the grip site between 2 cm below and 1 cm above the bar grasp in 86–100% of cases, while closes 1–4 cm too high grasp in only 0–56%; so the compensated policy's slightly lower approach in the training environment (≈1 mm/step more descent) is safe, and the target failures (robot0 closing 1–3 cm too high) match the identified mechanism. I finish with a verification that the saved edit is exactly Fix A (only b0 changed, by the computed shift), that the submitted weights reproduce the predicted actions on the target observations, and update the notes.

```python
cur = current_weights()
print('edited tensors:', edited())
print('b0 edit equals b0_fixA:', np.allclose(cur['b0'], b0_fixA), ' max |b0 change| %.4f' % np.abs(cur['b0']-b0).max())
print('other tensors unchanged:', all(np.array_equal(cur[n], load_original(n)) for n in ['W0','W1','b1','W2','b2']))
# predicted behaviour: submitted policy on recorded target pre-contact obs vs original policy on clean obs
asub = np.array([policy_act(cur, tg['obs'][k][t][None])[0] for k,s in enumerate(seeds) for t in range(0,18)])
print('submitted policy on target obs vs original on clean obs: mean diff max %.4f, rms mean %.3f (noise-only level)' % (np.abs((asub-ac).mean(0)).max(), np.sqrt(((asub-ac)**2).mean(0)).mean()))
# and on robot0 target approach states: commanded descent
Asub = policy_act(cur, Ot); dsub = cmd_disp(Ot, Asub, 0)
print('robot0 target-approach mean cmd disp (mm): original %s -> submitted %s' % ((1000*dr.mean(0)).round(2), (1000*dsub.mean(0)).round(2)))
with open('/work/notes.md','a') as f:
    f.write("- run 22: train grasp tolerance: z in [-2,+1]cm grasps 86-100%, >+1cm 0-56% -> lower approach safe.\n- run 23: verified submitted edit == Fix A (b0 only). FINAL.\n")
```