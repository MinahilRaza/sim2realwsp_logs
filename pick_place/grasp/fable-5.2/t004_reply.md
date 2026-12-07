HYPOTHESIS: In the target environment the gripper fingers move about 3x slower (finger speed saturates near 0.021 m/s instead of about 0.063 m/s, with a sluggish start), so the gripper has not closed on the carton by the time the policy's timed sequence starts lifting, and it has not opened in time at the compartment.

The finger traces confirm the gripper is the changed component: with the same opening command from the same state, training fingers go from 0.0208 to 0.036 m in about 6 steps (peak 0.063 m/s), while target fingers creep at a constant 0.0207 m/s and need about 19 steps. The range of finger travel is the same in both environments (0 to 0.04 m), so it is a speed change, not a range or sign change. The training trace also shows that a tiny positive command (+0.039) reverses the fingers as much as a full one, so only the sign of a[7] seems to matter (this matches my memory of robosuite's Panda gripper, which integrates sign(action) times a speed; I treat that as an assumption to check). Next I will quantify the closing and opening times in both environments over all episodes, and look at the failing target episodes around the grasp: when the close command starts, where the fingers are when the arm starts to lift, and what the carton does. If failures show the hand lifting while the fingers are still wider than the carton, the hypothesis is confirmed; if the fingers are already closed and the carton still is not held, something else (e.g. grip force) is involved.

```python
ee = OBS_FIELDS['eef_pos']; mp = OBS_FIELDS['milk_pos']

def finger_width(O):
    return O[..., 60] - O[..., 61]      # total opening (m)

# 1) finger speed per step as a function of the command sign, both envs
for name, O, A in [('train', O_tr, A_tr), ('target', O_tg, A_tg)]:
    w = finger_width(O)
    dw = w[:, 1:] - w[:, :-1]            # change of opening caused by action at t
    s = np.sign(A[:, :-1, 7])
    print(f'{name}: opening change per step  | close cmd: 1st pct {np.percentile(dw[s > 0], 1)*1000:.2f} mm, 5th {np.percentile(dw[s > 0], 5)*1000:.2f} mm'
          f' | open cmd: 95th {np.percentile(dw[s < 0], 95)*1000:.2f} mm, 99th {np.percentile(dw[s < 0], 99)*1000:.2f} mm, max {dw.max()*1000:.2f}, min {dw.min()*1000:.2f}')

# 2) around the first sustained close command: time course of width, eef z, milk z
def first_close(A, min_run=5):
    out = []
    for e in range(A.shape[0]):
        c = A[e, :, 7] > 0
        t0 = -1
        for t in range(20, 500 - min_run):
            if c[t:t + min_run].all():
                t0 = t; break
        out.append(t0)
    return np.array(out)

fc_tr = first_close(A_tr); fc_tg = first_close(A_tg)
print('\nfirst sustained close step: train median', np.median(fc_tr), ' target', fc_tg)

print('\nPer matched pair: close-start step, and at k steps after close start: width(mm) / eef z (cm above bin floor) / carton z rise (mm)')
ks = [0, 3, 6, 9, 12, 15, 20, 25, 30]
for j in range(len(seeds_t)):
    i = idx_tr[j]
    for nm, O, e, fc, ok in [('train ', O_tr, i, fc_tr[i], tr['success'][i]), ('target', O_tg, j, fc_tg[j], tg['success'][j])]:
        if fc < 0:
            print(f'seed {seeds_t[j]:2d} {nm} no close'); continue
        w = finger_width(O[e]) * 1000
        ez = (O[e, :, 51] - 0.80) * 100
        mz = (O[e, :, 9] - O[e, 0, 9]) * 1000
        txt = ' '.join(f'{w[min(fc + k, 499)]:5.1f}/{ez[min(fc + k, 499)]:5.1f}/{mz[min(fc + k, 499)]:5.1f}' for k in ks)
        print(f'seed {seeds_t[j]:2d} {nm} {"S" if ok else "F"} close@{fc:3d}: {txt}')
```