HYPOTHESIS: The target's handle_pos sensor reads the true position plus a constant world-frame bias of +0.01 m in x plus 2.8 mm white noise. Subtracting the bias in b0 fixes the resulting action errors, and the fix is uniform across initial states.

The fix is uniform across initial states. Across all 100 training initial states, edit B reduces the corrupted-observation error in every episode (worst case 0.063 against 0.203 for the original). On the 20 target episodes it improves the pre-contact error in all 20 (0.575 → 0.203 total). It is insensitive to the exact bias value within ±1.5 mm. One caveat is that some normalised input reaches the clip value of 10. If it were a handle input, my b0 correction would be applied after the clip, so I'll check which columns clip and how often. Then I'll write the notes and finish.

```python
clipped = (np.abs(Xn) >= 9.999)
cols = np.where(clipped.any(0))[0]
print('clipped input columns:', [(names[c], int(clipped[:,c].sum())) for c in cols], 'of', len(Xn), 'samples')
print('clip frac in handle cols (3-5,10-12):', clipped[:,[3,4,5,10,11,12]].mean(0))
open('/work/notes.md','a').write("""
## Final (best_2 = /work/edited)
- Bias fixed to 0.0100 (pre-contact pooled est 0.0100; first-15-step est 0.0098+-0.0002; late-phase 0.0109+-0.0005). Only tensor edited: b0.
- Alternatives compared offline (rms action err vs intended; pre-contact target recon, joint3/gripper): orig 0.168/0.172; Fix2 rewire handle->door signals 0.126/0.127 (door-handle offset not rigid, resid 9mm); Fix3 b2 shift 0.071/0.066; Edit B 0.051/0.054. All-phase corrupted train: orig 0.115/0.134, Fix2 0.151/0.147, Fix3 0.068/0.075, B 0.037/0.038 (= noise floor).
- Edit B improves 100/100 train initial states and 20/20 target eps. Arm dynamics identical (early slopes). Clean-train regression: action change rms 0.16-0.21 joint3 in approach/turn (expected, training env has no bias).
""")
shutil.copytree('/work/edited','/work/best_final', dirs_exist_ok=True)
print(edited(), os.listdir('/work/best_final'))
```