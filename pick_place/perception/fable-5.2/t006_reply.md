HYPOTHESIS: The target environment adds delta(t) = constant world-frame offset b ≈ (+0.015, +0.015, 0) m plus white Gaussian noise (std 3 mm/axis) to the observed carton position — the same sample enters milk_pos as delta and milk_to_eef_pos as R(t)^T·delta — so the policy aims its grasp ~2.1 cm away from the real carton and misses or delays the grasp.

The model is now confirmed exactly: with both fields carrying the same delta(t), the residual in untouched steps is 5e-4 (identical to training, which is just carton settling), and at step 0 R0·m2e(0) equals the milk_pos perturbation to 3e-8. The offset fitted from the reward-encoded true distance is the same in every time window, (0.0151, 0.0148, -0.0002) m with residual 3.0 mm, so it is constant through the episode and across both bins. Next I want the failure mechanics and the pathway: where is the hand really relative to the carton when the policy closes the gripper in target versus training, how the offset looks in the gripper frame (R^T·b depends on hand yaw, which matters for whether a constant correction is enough), and how strongly actions respond to each corrupted field. I will apply the perturbation model to clean training observations and measure the action change separately for milk_pos offset, milk_to_eef_pos offset, both, and noise only.

```python
b_w = np.array([0.015, 0.015, 0.0])   # estimated offset (fits: 0.0148-0.0151, 0.0148-0.0149, 0) -> rounded
W = {n: load_original(n) for n in NAMES}
OT = tr['obs'].astype(np.float64); E, T, _ = OT.shape
PH = tr['phases']

def corrupt(O, b=b_w, noise_std=0.0, rng=None, fields=('milk', 'm2e')):
    O2 = O.copy(); Ef, Tf, _ = O.shape
    dl = np.broadcast_to(b, (Ef, Tf, 3)).copy()
    if noise_std > 0: dl = dl + rng.normal(0, noise_std, size=(Ef, Tf, 3))
    R = Rot.from_quat(O[:, :, eq].reshape(-1, 4))
    if 'milk' in fields: O2[:, :, mp] += dl
    if 'm2e' in fields:  O2[:, :, me] += R.inv().apply(dl.reshape(-1, 3)).reshape(Ef, Tf, 3)
    return O2

# offset in gripper frame over the training data
Rall = Rot.from_quat(OT[:, :, eq].reshape(-1, 4))
bg = Rall.inv().apply(np.tile(b_w, (E * T, 1))).reshape(E, T, 3)
first_grasp = tr['phase_first_step'][:, 1]
pre = np.zeros((E, T), bool)
for i in range(E):
    g = first_grasp[i] if first_grasp[i] >= 0 else T
    pre[i, :g] = True
print('R^T b over all train steps : mean', bg.mean((0, 1)), 'std', bg.std((0, 1)), 'min', bg.min((0, 1)), 'max', bg.max((0, 1)))
print('R^T b before first grasp   : mean', bg[pre].mean(0), 'std', bg[pre].std(0))
near = pre & (np.linalg.norm(OT[:, :, me], axis=2) < 0.12)
print('R^T b pre-grasp, hand <12cm: mean', bg[near].mean(0), 'std', bg[near].std(0), 'min', bg[near].min(0), 'max', bg[near].max(0))
print('R^T b after first grasp    : mean', bg[~pre].mean(0), 'std', bg[~pre].std(0))

# sensitivity: action change on clean train obs under each component of the perturbation
a0 = policy_act(W, OT.reshape(-1, 64)).reshape(E, T, 8)
rng = np.random.default_rng(0)
cases = {'offset milk_pos only': corrupt(OT, fields=('milk',)),
         'offset m2e only     ': corrupt(OT, fields=('m2e',)),
         'offset both         ': corrupt(OT),
         'noise only (3mm)    ': corrupt(OT, b=np.zeros(3), noise_std=0.003, rng=rng),
         'offset + noise      ': corrupt(OT, noise_std=0.003, rng=np.random.default_rng(1))}
phase_masks = {'pre-grasp': pre, 'near(<12cm) pre-grasp': near, 'grasped': PH[:, :, 1], 'after place': PH[:, :, 4]}
for cname, Oc in cases.items():
    ac = policy_act(W, Oc.reshape(-1, 64)).reshape(E, T, 8)
    da = ac - a0
    print(f'\n{cname}')
    for pname, m in phase_masks.items():
        print(f'   {pname:22s} rms dA joints {np.sqrt((da[m][:, :7]**2).mean(0))}  gripper {np.sqrt((da[m][:, 7]**2).mean()):.3f}  mean dA {da[m].mean(0)}')
```