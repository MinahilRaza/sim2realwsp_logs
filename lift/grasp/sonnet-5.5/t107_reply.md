HYPOTHESIS: The target's sticky tilted holds are a fully frozen arm over an unlifted, held cube, a state that occurs in no training episode, and releasing the cube there is only useful if the policy, once the fingers read as open, does something different from re-freezing.

Run 105 gave a clean signature: cube z < 0.835, fingers 30-62 mm, gz > -3 cm, norm(joint_acc) < 0.05 and norm(joint_vel) < 0.02 fires in 0 of 100 training episodes (the lowest joint_acc norm in any pre-lift window is 0.26) and in 563 steps of target eps 16 and 18 only. Before building a release gate for it, I need the counterfactual. I'll take those frozen target steps, set the finger readings to partly open (fs = 50, 56, 62, 70, 80 mm, finger velocity 0) and look at the original policy's arm action size, its projection on the approach direction, and a7. If the arm wakes up and a7 is negative or the arm moves away from the cube, a release gives a real change of state. If the arm stays frozen and a7 stays positive, a release just re-closes on the same pose and is not worth the added units.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
F = OBS_FIELDS
c_tg, ja_tg, jv_tg = frozen_cond(TG_O)
fr_idx = [(e, t) for e in (16, 18) for t in np.where(c_tg[e])[0]]
O_f = np.array([TG_O[e, t] for e, t in fr_idx]); print("frozen target samples:", len(O_f))
print("mean gx,gy,gz (cm):", O_f[:, 7:10].mean(0) * 100, " mean fs", ((O_f[:, 56] - O_f[:, 57]) * 1000).mean(), " cz-80 (cm)", (O_f[:, 2].mean() - 0.80) * 100)
a0 = policy_act(Worig, O_f)
print("original on frozen obs: |a_arm| %.3f, a7 %+.2f, approach-dir proj %.3f, lift-dir proj %.3f" % (np.abs(a0[:, :7]).mean(), a0[:, 7].mean(), a0[:, :7].mean(0) @ appr / np.linalg.norm(appr), a0[:, :7].mean(0) @ lv / np.linalg.norm(lv)))
for fs_t in (50, 56, 62, 70, 80):
    O2 = O_f.copy(); O2[:, 56] = fs_t / 2000.0; O2[:, 57] = -fs_t / 2000.0; O2[:, F['gripper_qvel']] = 0.0
    a = policy_act(Worig, O2)
    print(f"fs={fs_t} mm (vel 0): |a_arm| {np.abs(a[:, :7]).mean():.3f}  a7 {a[:, 7].mean():+.2f} frac a7>0 {np.mean(a[:,7]>0):.2f} | approach proj {a[:, :7].mean(0) @ appr / np.linalg.norm(appr):+.3f}  lift proj {a[:, :7].mean(0) @ lv / np.linalg.norm(lv):+.3f}")
# same but also with fingers opening (positive finger velocity, i.e. a release in progress)
for fs_t, v in ((56, 0.05), (62, 0.1)):
    O2 = O_f.copy(); O2[:, 56] = fs_t / 2000.0; O2[:, 57] = -fs_t / 2000.0; O2[:, 58] = v; O2[:, 59] = -v
    a = policy_act(Worig, O2)
    print(f"fs={fs_t} mm, opening vel {v}: |a_arm| {np.abs(a[:, :7]).mean():.3f}  a7 {a[:, 7].mean():+.2f} | approach proj {a[:, :7].mean(0) @ appr / np.linalg.norm(appr):+.3f}")
# what does the policy do in a *normal* open-finger state at the same relative cube position (train, just before close): reference
ref = []
for e in range(100):
    i = np.where(TR_A[e, 50:, 7] > 0.3)[0]
    if len(i): ref.append(TR_O[e, i[0] + 50 - 2])
ref = np.array(ref); ar = policy_act(Worig, ref)
print("reference pre-close states: |a_arm| %.3f a7 %+.2f gz %.2f cm fs %.1f" % (np.abs(ar[:, :7]).mean(), ar[:, 7].mean(), ref[:, 9].mean()*100, ((ref[:, 56]-ref[:, 57])*1000).mean()))
```