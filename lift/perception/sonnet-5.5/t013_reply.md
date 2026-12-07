HYPOTHESIS: the target adds a constant +1.0 cm bias in x (not in y or z) plus independent Gaussian noise of 3 mm per axis to cube_pos and gripper_to_cube_pos. The bias pushes the grasp off-center in x, so the cube slips out, and the noise adds jitter on top.

This links the bias to the failures. In training, failing episodes have a more negative true g2c_x at the grasp, with a median around −1.7 cm, than successes (mean −0.6 ± 0.9 cm). In the target, the true g2c_x averages about 0.7 cm more negative than in the matched training episodes. The eef overshoots in +x because the policy believes the cube is 1 cm further along. The three newly failing episodes (0, 10, 11) have true offsets of −2.85, −2.79 and −1.55 cm. I'll save the bias correction now as edit 1: b0 minus the contribution of a +1 cm shift on inputs 0 and 7. I'll keep a copy and write the notes. After that I'll examine the noise sensitivity per axis before deciding whether a second edit is justified.

```python
import shutil, os
b0_new32 = b0_new.astype(b0o.dtype)
save_edit('b0', b0_new32)
print(edited())
os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', f), '/work/best_1/'+f)
print(os.listdir('/work/best_1'))
notes = """# Notes
## Findings
- Target success 16/20 (matched train eps 19/20; train overall 91%). New failures: eps 0,10,11 (cube lifted then lost).
- Initial obs differ ONLY in cube_pos (0:3) and gripper_to_cube_pos (7:10); joint/eef/gripper identical, cube_quat identical.
- Target cube_pos obs = true + bias(+0.0100 x, 0 y, 0 z; SE 1e-4, from 20 eps x 20 static steps) + white Gaussian noise sigma=0.003 per axis (xyz independent, lag1 autocorr ~0), same noise in g2c (g2c = cube - eef exactly in both datasets).
- Reward inversion (grasp=0 steps) confirms obs g2c offset ~ +0.0104 x vs true (train fit subtracts geometry const 0.0015).
- Mechanism: policy believes cube 1cm further in +x -> overshoots eef in +x -> true g2c_x in hold ~0.7cm more negative than train (off-centre grasp on pads) -> slips. Train failures have g2c_x median ~ -1.7cm vs success mean -0.6cm.
- Counterfactual (train obs + bias): systematic action shift hold phase: j3 +0.08, j5 +0.066, j6 +0.075, j2 -0.03, grip -0.06. Noise alone: zero mean shift but rms jitter j2 0.25, others ~0.08.
## Edits
- Edit 1 (saved, /work/best_1): b0 -= W0[:,0]*0.010/sd0 + W0[:,7]*0.010/sd7  (policy reads inputs corrected for +1cm x bias). Exact by construction: edited(shifted obs) == original(clean obs) to 4e-8.
## TODO
- decide whether noise (sigma 3mm) needs mitigation.
"""
open('/work/notes.md','w').write(notes)
```