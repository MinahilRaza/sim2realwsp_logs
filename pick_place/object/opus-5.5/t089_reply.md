HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

Run 88 corrects an assumption I had made. The constant-bias weight edit build_F2 (same constant joint shift DQ at every state) reaches only 0.62 good / 0.17 above in target geometry, against base 0.34 / 0.48. Run 80's "mean-direction" result of 0.94 came from the observation transform remap_meandir. That transform apparently still remaps joints per state, so it cannot be written as a bias. It still holds 0.96 in train, and the half-height grid shows it improves every carton height.

So the per-state structure of the joint shift matters. I need to see exactly what remap_h does, and where per-frame dq(q) differs from the constant DQ, to find out which joint inputs carry the policy's sense of height. If that variation is roughly linear in q, I can build an affine joint remap q' = (I+M)q + c analytically from the kinematics and write it exactly into W0/b0. That would recover the exact transform's effect.

```python
for k in ['remap_h','remap_norel','remap']:
    try: print('====',k); print(inspect.getsource(globals()[k])[:1600])
    except Exception as ex: print(k,'NO SOURCE',ex)
# per-frame dq along approach frames vs constant DQ
Oap = Oo[:, 5:120].reshape(-1,64)[::7]
dqs = np.array([dq_up(q, DZH) for q in Oap[:,14:21]])
print('n', len(dqs), 'per-frame dq mean', np.round(dqs.mean(0),4), 'std', np.round(dqs.std(0),4))
print('DQ (const)       ', np.round(DQ,4))
```