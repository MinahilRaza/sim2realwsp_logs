HYPOTHESIS: The target carton is a scaled-down carton (body origin rests 1.9 cm lower, top about 3.8 cm lower, narrower); the policy brings the hand to the contact height learned for the tall carton (about 5.6 cm above the carton origin), which is the top edge of the short carton, because its closing/descent decisions are tied mainly to absolute hand height rather than to the carton-relative inputs.

The counterfactual tool works: the inverse kinematics is exact to machine precision, a 3.8 cm vertical displacement corresponds to an almost constant joint shift (mainly joints 1, 3, 5: 0.104, 0.048, 0.057 rad, standard deviation below 0.01), and the commanded Cartesian motion computed from actions correlates 0.85-0.87 with the actual next-step hand motion. Now I will use it to map the original policy's behaviour versus hand height: for pre-contact observations near the first closing, displace the hand vertically from -6 to +4 cm and record the gripper command and commanded vertical motion, binned by hand height above the carton origin, separately for training and target observations. If the hypothesis is right, the two environments will show the close transition at the same absolute hand height, i.e. about 1.9 cm higher above the origin in the target.

```python
def pre_contact_states(obs, fc, offs=range(-10, 3)):
    X = []
    for e in range(obs.shape[0]):
        for o in offs:
            t = fc[e] + o
            if t > 5: X.append(obs[e, t])
    return np.array(X)
def height_profile(Wt, X, ds=np.arange(-0.07, 0.0451, 0.005)):
    res = []
    for d in ds:
        X2, _, _ = displace(X, np.array([0, 0, d]))
        out = raw_out(Wt, X2.astype(np.float32))
        cz = cart_cmd(X2, out)[:, 2]
        res.append((d, X2[:, 51].mean(), (X2[:, 51] - X2[:, 9]).mean(), out[:, 7].mean(), (out[:, 7] > 0).mean(), cz.mean() * 1000, (cz > 0).mean()))
    return np.array(res)
Xtr = pre_contact_states(obs_tr, fc_tr); Xtg = pre_contact_states(obs_tg, fc_tg)
Xtr_m = pre_contact_states(obs_tr[seeds], fc_tr[seeds])
print('n states', len(Xtr), len(Xtg), len(Xtr_m))
for nm, X in [('TRAIN (matched seeds)', Xtr_m), ('TARGET', Xtg), ('TRAIN all', Xtr)]:
    pr = height_profile(W, X)
    print(nm); print('   d(cm)  eef_z  eef-milk  grip_raw  frac_close  cmd_dz(mm)  frac_up')
    for r in pr:
        print(f'   {r[0]*100:+5.1f}  {r[1]:.3f}  {r[2]:.3f}   {r[3]:+6.2f}    {r[4]:.2f}       {r[5]:+6.2f}     {r[6]:.2f}')
```