HYPOTHESIS: The target environment makes the arm about 0.71x as fast and delays every action by two control steps; the policy's gripper set point depends on the arm speed it reads, and its relay-type feedback loops cannot tolerate the dead time, so the fingers swing widely and close at the wrong moment.

The reconstruction works: advancing a recorded observation by the true two-step joint displacement reproduces the recorded hand position to 0.04 mm, the hand quaternion to 5e-5 and the carton-in-gripper position to 0.08 mm when the carton is static, and the carton pose to 0.3-0.5 mm when it is held (the site quaternion has occasional sign jumps that no smooth model can follow). I can now state and run an offline test of anticipation. Because an action issued at step t only acts from step t+2, the action that should be issued at t is the one the (speed-corrected) policy would choose for the state at t+2. On the target recordings I will compare that reference with (a) the policy acting on the current state, and (b) the policy acting on the current state advanced by velocity times a horizon of 1, 2 or 3 steps for the arm and the fingers, separately for the approach and the hold. If advancing by about two steps reduces the mismatch to the future reference and improves agreement of the gripper command's sign, anticipation is worth building into the first layer; if not, the unpredictable fast switching dominates and I should look at gains instead.

```python
ALPHA = 0.71
def Xread(o, c_v=ALPHA, c_a=None):
    o = o.copy(); o[..., JV] = o[..., JV] / c_v
    if c_a: o[..., JA] = o[..., JA] / c_a
    return o
def pol(o):
    return policy_forward(W, o.reshape(-1, 64))[5]

def future_check(obs_all, phases, delay=2, horizons=(0, 1, 2, 3), reader=Xread, name=''):
    ts = np.arange(6, 480)
    A = obs_all[:, ts].reshape(-1, 64); B = obs_all[:, ts + delay].reshape(-1, 64)
    g_now = phases[:, ts, 1].reshape(-1)
    first_g = np.array([p if p >= 0 else 500 for p in np.argmax(phases[:, :, 1], 1) + np.where(phases[:, :, 1].any(1), 0, 500)])
    before = (ts[None, :] < (first_g[:, None] - 2)).reshape(-1)
    ref = np.clip(pol(reader(B)), -1, 1)
    ref_raw = pol(reader(B))
    v = A[:, JV].astype(np.float64); gv = A[:, 62:64].astype(np.float64)
    res = {}
    for h in horizons:
        if h == 0:
            adv = A
        else:
            adv_s = advance_obs(A, h * dt * v, carton='static', dgrip=h * dt * gv)
            adv_h = advance_obs(A, h * dt * v, carton='held', dgrip=h * dt * gv)
            adv = np.where(g_now[:, None], adv_h, adv_s)
        out = pol(reader(adv)); c = np.clip(out, -1, 1)
        res[h] = (np.abs(c - ref), np.sign(out[:, 7]) == np.sign(ref_raw[:, 7]))
    for label, mask in (('approach (before first grasp)', before), ('hold (grasp contact)', g_now), ('all', np.ones_like(before))):
        print(f'{name} {label}: n={mask.sum()}')
        for h in horizons:
            err, sg = res[h]
            print(f'   horizon {h}: mean |a - a_ref(t+{delay})| arm {err[mask][:, :7].mean():.3f}  per-joint {np.round(err[mask][:, :7].mean(0), 2)}  gripper {err[mask][:, 7].mean():.3f}  gripper sign agreement {sg[mask].mean():.3f}')
    return res
_ = future_check(obs_tg, tg['phases'], name='TARGET')
# position-only prediction error of the advanced state (how close is the advanced observation to the real future one), approach
ts = np.arange(6, 480); A = obs_tg[:, ts].reshape(-1, 64); B = obs_tg[:, ts + 2].reshape(-1, 64)
xA = normalize(A); xB = normalize(B)
print('\nnormalised-input distance to the real observation 2 steps later (rms over all target steps), per field: no advance | advance h=2 (static carton)')
adv2 = advance_obs(A, 2 * dt * A[:, JV].astype(np.float64), carton='static', dgrip=2 * dt * A[:, 62:64].astype(np.float64)); xadv = normalize(adv2)
for k, s in OBS_FIELDS.items():
    print(f'  {k:18s} {np.sqrt(((xB[:, s]-xA[:, s])**2).mean()):.3f} | {np.sqrt(((xB[:, s]-xadv[:, s])**2).mean()):.3f}')
```