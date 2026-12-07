HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's approach is one fixed diagonal motion timed for the training geometry, so from the same home pose it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; its absolute hold height also leaves a thinner lift margin.

Run 62 refutes the idea that robot1's positive-yaw problem is just insufficient delay. Raising its gamma from 1.97 to 3.0 moves its touchdown in the +40 to +61 degree bin from step 20 to step 35, but the clean share there stays at 0.00, and the stronger delay damages training (robot1 clean falls from 0.90 to 0.65). So gamma near 2 remains the right value for robot1, and the steep-positive-yaw bin (about 16% of starts) has a different cause. This run looks at that bin in detail: the median robot1 path relative to its handle (lateral, radial, height) over time for yaw above +40 degrees, in the training geometry with the original policy (where 75% are clean), in the target geometry with the original policy, and in the target with the edit at both gammas. If the target path converges to a radial or lateral offset that differs from the training one by about the 1.4 cm handle shift or more, the policy is steering robot1 to the wrong place at steep yaw, a horizontal mis-reading that a re-reading edit could address. If the path is still moving outward at touchdown, it is a speed limit that only more time in the air could solve.

```python
def path_bin(name, P, b, m_, r=1, ts=(0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60)):
    ts = [t for t in ts if t < P.shape[1]]
    rp_ = rel_path(P[m_], r, b); c, _ = clear_now(P[m_], r, b)
    print(f'{name:34s} r{r} n={m_.sum():2d} (x,y,z;clear-share): ' + ' '.join(f't{t}:({np.median(rp_[:, t, 0])*1000:+.0f},{np.median(rp_[:, t, 1])*1000:+.0f},{np.median(rp_[:, t, 2])*1000:+.0f};{(c[:, t] > 0.004).mean():.2f})' for t in ts))
m_hi = yr_tr >= 40; m_mid = (yr_tr >= -20) & (yr_tr < 20); m_lo = yr_tr < -40
free_orig_T = free_rollout_freeze(lambda o: policy_act(W_orig, o.astype(np.float32)), init_T, 70, 0.084, freeze=False)[0]
free_orig_R = free_rollout_freeze(lambda o: policy_act(W_orig, o.astype(np.float32)), init_R, 70, 0.07, freeze=False)[0]
for lab, m_ in (('yaw>+40', m_hi), ('|yaw|<20', m_mid), ('yaw<-40', m_lo)):
    print(f'=== {lab}')
    path_bin('TRAIN recorded', obs_tr[:, :70].astype(float), 0.07, m_)
    path_bin('TRAIN pred orig (free)', free_orig_R, 0.07, m_)
    path_bin('TARGET pred orig (free)', free_orig_T, 0.084, m_)
    path_bin('TARGET edit g1=1.97 (freeze)', DIAG[1.97]['TARGET']['P'][:, :70], 0.084, m_)
    path_bin('TARGET edit g1=3.0 (freeze)', DIAG[3.0]['TARGET']['P'][:, :70], 0.084, m_)
    path_bin('TARGET hover B', HOV[('TARGET', 'B')][:, :70], 0.084, m_)
# robot0 for its weak bin (+20..+40) as well
m_r0w = (yr_tr >= 20) & (yr_tr < 40)
print('=== robot0, yaw +20..+40')
path_bin('TRAIN recorded', obs_tr[:, :70].astype(float), 0.07, m_r0w, r=0)
path_bin('TARGET edit g1=1.97 (freeze)', DIAG[1.97]['TARGET']['P'][:, :70], 0.084, m_r0w, r=0)
```