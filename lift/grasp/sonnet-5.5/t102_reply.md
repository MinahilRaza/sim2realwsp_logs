HYPOTHESIS: The gate edit behaves as designed (it forces "open" only where the cube is more than about 3 cm below the eef) and leaves the rest of the policy essentially unchanged, so it is safe to save as the first candidate.

Run 100 verified the construction on all 60,000 recorded observations. The gate value r is +0.995 for gz below -3.2 cm and -0.97 or lower for gz above -2.7 cm, so the a7 shift is -7.9 inside the gate and 0.00 outside. In the far region the edited a7 is exactly -1 in 100% of steps (the original wanted to close in 14.8% of them). Outside the gate the changes come only from replacing the two units by their mean activations: arm 0.007 mean absolute difference (maximum 0.068), a7 0.007, and the a7 sign differs in 0.25% of near steps. I will save the six tensors as edit 1, copy it to /work/best_1, and add it to the notes. Then I'll examine the one target failure the gate does not cover (ep 6, the early high close that holds without lifting).

```python
import numpy as np, shutil, os
for n in NAMES:
    save_edit(n, Wg[n].astype(np.float32) if load_original(n).dtype == np.float32 else Wg[n])
print("edited tensors:", edited())
# verify saved edit reproduces the tested network
Wchk = {n: load(n) for n in NAMES}
a_chk = policy_act(Wchk, ALL_O[::7]); a_ref = policy_act(Wg, ALL_O[::7])
print("max |saved - tested| action:", np.abs(a_chk - a_ref).max())
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited', '/work/best_1')
with open('/work/notes.md', 'a') as f:
    f.write("""
## Run 100-101: EDIT 1 saved (copy in /work/best_1)
- Gate GZ3 built with L0 unit 44 (u=tanh(5*(-gz_cm-3))), L1 unit 70 (relay tanh(3u)), W2[7,70]=-4, b2[7] compensated. Removed units replaced by mean activations (b1/b2).
- Verified on 60000 recorded obs: a7 shift -7.9 for gz<-3.2cm, 0.00 for gz>-2.7cm; away from gate |d arm| 0.007 (max 0.068), |d a7| 0.007, a7 sign flips 0.25%.
- Predicted: absorbing/lost-cube states (9/9 train failures, target eps 15,16) get a re-approach with open fingers; clean lifts untouched.
- Open issue: target ep 6 (early high close after contact kick, held at gz -1.1 without lifting, arm vibrating) not covered.
""")
print("saved")
```