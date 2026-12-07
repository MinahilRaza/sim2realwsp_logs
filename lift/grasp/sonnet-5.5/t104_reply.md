HYPOTHESIS: The target's fingers settle about 1 mm wider than in training (less cube rotation and a stiffer contact), and the policy's "grasped, now lift" response depends on the finger opening reading, so in marginal episodes like ep 6 the lift is never triggered.

Run 102 shows that ep 6 in the target hovers (eef rise -0.08 cm versus +1.63 cm in train) with a net lift drive of +0.054 versus +0.114, while all hold phases chatter (lag-1 autocorrelation -0.5 to -0.95) with a small net drive. Swapping the train gripper_qpos into the target ep 6 states raises the lift projection from +0.054 to +0.328, the same order of effect as swapping cube position (+0.44) or gripper-to-cube (+0.40). From runs 84 and 85, the fingers in the target settle a median of about +1.1 mm wider in the regular episodes. So I'll measure how strongly the lift drive depends on the finger-opening reading: shift the gripper_qpos inputs (symmetrically, by -1, -2, -3, -5 mm) in ep 6 target hold states, in the pre-lift states of the clean target episodes, and in train pre-lift states, and see the projection on the lift direction and the a7 command. If a 1-2 mm shift moves the lift drive substantially, an input-offset edit is physically motivated; if not, it is not the lever.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
F = OBS_FIELDS
Wo = Worig
def shift_fs(O, d_mm):
    O2 = O.copy(); O2[:, 56] = O[:, 56] - d_mm / 2000.0; O2[:, 57] = O[:, 57] + d_mm / 2000.0; return O2
def proj_of(O):
    a = policy_act(Wo, O)
    return a[:, :7].mean(0) @ lv / np.linalg.norm(lv), np.linalg.norm(a[:, :7].mean(0)), a[:, 7].mean()
# sets: ep6 target hold; clean target eps pre-lift (6 steps before lift onset .. onset); clean train pre-lift
ep6 = TG_O[6, 110:200]
clean = [e for e in range(20) if e not in (0, 6, 8, 15, 16, 18)]
def prelift(O, eps):
    out = []
    for e in eps:
        t = np.where(O[e, :, 2] > 0.84)[0][0]
        out.append(O[e, t-8:t+1])
    return np.concatenate(out)
pl_tg = prelift(TG_O, clean); pl_tr = prelift(TR_O, clean)
hold_tg = np.concatenate([TG_O[e, np.where(TG_O[e, :, 2] > 0.84)[0][0] + 20: np.where(TG_O[e, :, 2] > 0.84)[0][0] + 100] for e in clean])
print("mean fs (mm): ep6 hold", fs_of1(ep6).mean(), " prelift tg", fs_of1(pl_tg).mean(), " prelift tr", fs_of1(pl_tr).mean(), " hold tg", fs_of1(hold_tg).mean())
print("rows: proj on lift dir / |mean arm a| / mean a7   for fs shift d (mm; negative = narrower reading)")
for d in (0, -1, -2, -3, -5):
    r = [proj_of(shift_fs(S, d)) for S in (ep6, pl_tg, pl_tr, hold_tg)]
    print(f"d={d:+d}  ep6hold {np.round(r[0],3)} | prelift_tg {np.round(r[1],3)} | prelift_tr {np.round(r[2],3)} | hold_tg {np.round(r[3],3)}")
```