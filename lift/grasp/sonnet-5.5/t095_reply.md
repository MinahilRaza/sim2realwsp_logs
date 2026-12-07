HYPOTHESIS: Many failures end in an absorbing state where the fingers are closed on nothing (or on a cube that has fallen away) while the policy keeps commanding "close"; since the policy's only exit from it is to open the gripper, a narrow gate on "fingers closed and cube clearly far from the eef" would convert permanent failures into regrasp attempts.

Run 93 shows that yaw alone does not separate outcomes in the target (failures at -21, 36 and -40 degrees). In training, failure rises only for |yaw| above 30 degrees (15% and 31%), and the policy barely rotates the wrist (slope -0.00017 per degree), so a yaw-alignment controller would be a new behaviour that I cannot validate offline, and I drop it. A more verifiable target is the absorbing "closed on nothing" state, which was behind 5 of 9 training failures and target ep 15. Before building a gate, I'll list the final state of every failed episode in train and target (cube height, eef-to-cube vector, finger opening, final a7 and arm action size, and how long the episode was in the state "fingers below 62 mm and cube more than 3 cm below the eef"). I will also count, for all successful episodes, the steps where that same condition holds, to check that the gate would not fire in normal grasps.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
gq = F['gripper_qpos']
def fs_of(O): return (O[..., gq][..., 0] - O[..., gq][..., 1]) * 1000
def cond(O, thr_gz=-3.0, fs_hi=62.0):
    fs = fs_of(O)
    return (O[..., 9] * 100 < thr_gz) & (fs < fs_hi)
for name, O, A, S in (("TRAIN", TR_O, TR_A, TR_S), ("TARGET", TG_O, TG_A, TG_S)):
    C = cond(O)
    print(f"== {name}: failed episodes final state")
    print(" e | cz-80 | gz  gx  gy (cm) | fs | a7(last20) | |a_arm|(last20) | steps cond | first cond t")
    for e in np.where(S == 0)[0]:
        o = O[e, -1]
        n = C[e].sum(); ft = np.where(C[e])[0]
        print(f"{e:3d} | {o[2]*100-80:5.2f} | {o[9]*100:5.2f} {o[7]*100:5.2f} {o[8]*100:5.2f} | {fs_of(o):5.1f} | {A[e,-20:,7].mean():+.2f} | {np.abs(A[e,-20:,:7]).mean():.3f} | {n:3d} | {ft[0] if n else -1}")
    ok = S == 1
    n_ok = C[ok].sum(1)
    print(f"{name}: successful episodes with cond steps >0: {(n_ok>0).sum()} of {ok.sum()}; max steps {n_ok.max()}; total {n_ok.sum()}")
    for e in np.where(ok)[0][n_ok > 0]:
        ft = np.where(C[e])[0]
        print(f"   success ep {e}: cond steps {len(ft)} at t={ft[:12]}  cz at those steps {np.round(O[e, ft[:6], 2]*100-80, 1)}")
```