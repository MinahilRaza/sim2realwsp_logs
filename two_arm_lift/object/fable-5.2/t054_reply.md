HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's approach is one fixed diagonal motion (saturated shoulder descent plus outward steering) timed for the training geometry, so from the same home pose it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; its absolute hold height also leaves a thinner lift margin.

Run 53 made the mechanism concrete. In training the gripper travels a straight diagonal relative to its handle, from (radial -70, height +81) mm to touchdown at (-18, +20) mm at step 25. In the target it starts at (-84, +53) mm, so the same motion reaches bar-top height at step 15 while still 50 mm inside, and the recorded failures sit at (-51, +20) mm from step 20 onward. With A+B at x1.0 the predicted target path first rises to +79 mm, almost exactly the training start height above the handle, and then follows the training diagonal to (-18, +21) mm. So the delay edit works by restoring the training relative start geometry rather than by an arbitrary timer, which gives the principled reason for the zero hover level. Before settling on the approach edit I need to re-verify component B on its own purpose, the hold height, since I no longer have that analysis. This run takes recorded target hold states from successful episodes and computes the intended vertical gripper motion under the original weights and under `W_B`, on the recorded states and on copies with the whole system (pot, handles, both arms) raised by 1.4, 2.8 and 4.2 cm. B is confirmed if the intended motion is clearly upward on the recorded states, near zero at +2.8 cm and downward at +4.2 cm, with the gripper commands staying closed; it is refuted if the zero crossing sits elsewhere or the grippers open.

```python
def raise_system(obs, dz):
    o = obs.copy().astype(float)
    o[..., 2] += dz; o[..., 9] += dz; o[..., 12] += dz
    for r in (0, 1):
        o = move_robot(o, r, np.array([0, 0, dz]))
    return o
def hold_report(label, obs_h, Wlist):
    print(f'--- {label}: n={len(obs_h)} states; pot bottom above table (cm) median {np.median(obs_h[:, 2] - (0.084 if "TARGET" in label else 0.07) - 0.8)*100:.1f}')
    for dz in (-0.014, 0.0, 0.014, 0.028, 0.042):
        o = raise_system(obs_h, dz) if dz != 0 else obs_h.astype(float)
        line = f'   system raised {dz*100:+.1f} cm: '
        for nm, Wx in Wlist:
            i0, i1, g0_, g1_ = intended(Wx, o.astype(np.float32))
            line += f'| {nm}: intended dz mm/step r0 {np.median(i0[..., 2])*1000:+.2f} r1 {np.median(i1[..., 2])*1000:+.2f}, grip>0 share {np.mean(g0_ > 0):.2f}/{np.mean(g1_ > 0):.2f} '
        print(line)
rng = np.random.default_rng(0)
# target hold states: successful episodes, both grasped, t >= 200
m_h = succ_t[:, None] & (np.arange(500)[None, :] >= 200) & g_tg[:, :, 0] & g_tg[:, :, 1] & tg['phases'][:, :, 5].astype(bool)
oh_t = obs_tg[m_h]; oh_t = oh_t[rng.choice(len(oh_t), size=min(600, len(oh_t)), replace=False)]
hold_report('TARGET recorded hold states', oh_t, (('orig', W_orig), ('B', W_B), ('A+B', W_AB)))
g_tr_ = tr['phases'][:, :, 2:4].astype(bool)
m_h = succ_tr[:, None] & (np.arange(500)[None, :] >= 200) & g_tr_[:, :, 0] & g_tr_[:, :, 1] & tr['phases'][:, :, 5].astype(bool)
oh_r = obs_tr[m_h]; oh_r = oh_r[rng.choice(len(oh_r), size=600, replace=False)]
hold_report('TRAIN recorded hold states', oh_r, (('orig', W_orig), ('B', W_B), ('A+B', W_AB)))
s_sig = lambda o: (0.5 * (o[..., 9] + o[..., 12]) - o[..., 2] - 0.06) / 0.014
print('size signal s: target hold pct 5/50/95', pct(s_sig(oh_t)), '| train hold', pct(s_sig(oh_r)), '| target all steps', pct(s_sig(obs_tg)), '| train all steps', pct(s_sig(obs_tr)), '| train min/max', s_sig(obs_tr).min().round(2), s_sig(obs_tr).max().round(2))
```