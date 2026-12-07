HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b = (+0.0150, +0.0150, 0.000) m (SE 0.1 mm) plus white Gaussian noise of std ≈ 3.1 mm per axis. milk_to_eef_pos is computed from the corrupted position, and the policy is hurt mainly through that pathway: the gripper-frame error R^T·b shifts its estimate of where the carton sits relative to the hand by about 2 cm.

Over 1445 matched static steps the bias is (0.0150, 0.0150, −0.0001) m with standard error 0.1 mm. The 20 per-episode means agree to within ±0.8 mm, so the offset is constant, not episode-dependent. The noise is near-Gaussian, about 3 mm and white. I will record the findings in /work/notes.md. Then I will build two candidate first-layer corrections. Fix A subtracts b from the milk_pos pathway exactly and a constant R(q0)^T·b from the m2e pathway, with q0 a reference gripper orientation. Fix B also subtracts b exactly from milk_pos, but approximates R(q)^T·b to first order in eef_quat around q0. That makes the m2e correction follow the gripper orientation, as an analytic Taylor expansion with no fitting. Both are input-pathway edits that undo a known sensor bias inside the network's own computation. Here I will only measure how accurately each represents the true m2e error R(q)^T·b over all training states, in metres and per phase. Fix B should cut the x-component error (std 9 mm for the constant) to a few millimetres or less.

```python
notes = """# Notes (policy repair, milk carton PickPlace)
## Diagnosis (runs 1-15)
- Target vs train matched seeds: all obs fields identical at step 0 EXCEPT milk_pos and milk_to_eef_pos.
- True carton position (fitted from reward-implied true distance d, r=0.1(1-tanh(10d))) == training position; so carton NOT moved.
- Target milk_pos = true + bias b + white noise; b = (0.0150, 0.0150, -0.0001) m (SE 0.0001, 1445 static steps, consistent per-episode), noise std ~3.1mm/axis, lag-1 autocorr ~0.03.
- milk_to_eef_pos in target = R_t^T(milk_obs_t - eef_t) as in train (residual ~0.5mm) -> carries R^T b (orientation-dependent) + R^T noise.
- Counterfactual (corrupt train obs with model): mean |action change| pre-grasp arm 0.095 / grip 0.070; via m2e alone 0.086/0.059, via milk_pos alone 0.012/0.014; noise alone 0.017/0.020. => harm is mainly bias through m2e pathway.
- Gripper-frame m2e bias over train pre-grasp states: mean (0.005,-0.0176,0.004), std (0.009,0.0024,0.0024). eef_quat: x>0 always, no sign flips.
## Plan
- Fix A: b0 correction (exact for milk_pos; constant R(q0)^T b for m2e).
- Fix B: milk_pos exact + first-order Taylor of R(q)^T b in eef_quat (W0 eef_quat columns + b0).
"""
open('/work/notes.md','w').write(notes)
b_true = np.array([0.0150, 0.0150, 0.0])
def Rhom(q):  # homogeneous quadratic form of rotation matrix, q = (x,y,z,w)
    x,y,z,w = q
    return np.array([[w*w+x*x-y*y-z*z, 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), w*w-x*x+y*y-z*z, 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), w*w-x*x-y*y+z*z]])
def f_q(q, b=b_true): return Rhom(q).T @ b
def jac_f(q0, b=b_true, h=1e-6):
    J = np.zeros((3,4))
    for k in range(4):
        dq = np.zeros(4); dq[k]=h
        J[:,k] = (f_q(q0+dq,b)-f_q(q0-dq,b))/(2*h)
    return J
# reference orientation: normalized mean eef_quat over training pre-grasp + hold states
mask_ref = (pre|hold).reshape(-1)
q0 = Q[mask_ref].mean(0); q0 = q0/np.linalg.norm(q0)
print('q0', q0.round(4), 'check Rhom vs scipy', np.abs(Rhom(q0)-Rot.from_quat(q0).as_matrix()).max())
f0 = f_q(q0); J0 = jac_f(q0)
E_A = np.broadcast_to(f0, E_true.shape)
E_B = f0 + (Q - q0) @ J0.T
for nm_, Eh in [('none', np.zeros_like(E_true)), ('A const', E_A), ('B taylor', E_B)]:
    err = E_true - Eh
    print(f'{nm_:9s} pre-grasp RMS err', np.sqrt((err[pre_f]**2).mean(0)).round(4), ' hold', np.sqrt((err[hold_f]**2).mean(0)).round(4), ' all', np.sqrt((err**2).mean(0)).round(4), ' max all', np.abs(err).max(0).round(4))
```