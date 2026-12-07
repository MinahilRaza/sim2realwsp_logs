HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

The alternatives are now quantified. A plain bias shift of +0.7 gives the same approach coordination as the phase-unit edit (70% arriving in the training window) but harms the release: on the recorded target states it puts 3.5 close commands inside the 20-step release window, which lengthens the lag further, and it gives no advance. Rescaling the finger-velocity input by 3.1 does nothing useful for the approach (13% in window alone, and more early closing when combined with a bias). Slowing the arm by scaling its output rows is not viable: 61-67% of arm commands are saturated beyond ±1 and 29-40% would still be saturated at half scale, so the motion would be distorted rather than slowed. The phase-unit edit (+0.7 before the reversal, -2.5 after) is therefore the lead candidate. Before saving it I want to understand its remaining misses: which training initial states still arrive late or too early in the slow-gripper replay, and whether that relates to carton position, carton rotation or approach geometry in a way a better-targeted term could address.

```python
Wc = edit_combined(W, 0.7, 2.5)
Ws, A7s, ARMs = replay(Wc, D['tr'], eps_v, TMAX)
for i in range(len(eps_v)):
    seg = slice(trev_v[i]-18, TMAX+1); Ws[i, seg] = np.maximum(Ws[i, seg], gw_v[i])
ka = np.full(len(idx), -6.0); kc = np.full(len(idx), -5.0)
for i in idx:
    hit = np.where(Ws[i, trev_v[i]-18:trev_v[i]+6] <= gw_v[i] + 2)[0]
    if len(hit): ka[i] = 18 - hit[0]
    hit = np.where(Ws[i, trev_v[i]-40:trev_v[i]+6] < 60)[0]
    if len(hit): kc[i] = 40 - hit[0]
obs0 = D['tr']['obs'][eps_v, 1]
yaw = np.degrees(2*np.arctan2(obs0[:, 12], obs0[:, 13])) % 90        # carton rotation about z modulo 90 deg (square footprint)
Wb, _, _ = replay(W, D['tr'], eps_v, TMAX)
PE = pd.DataFrame(dict(seed=valid.seed.values, mx=valid.mx.values, my=valid.my.values, yaw90=yaw, grasp_w=gw_v, arr=ka, k60=kc, gap0=Ws[idx, trev_v] - gw_v, gap0_orig=np.maximum(Wb[idx, trev_v], gw_v) - gw_v,
                       w_rec15=D['tr']['width'][eps_v, trev_v-15], w_rec5=D['tr']['width'][eps_v, trev_v-5], lead_tr=valid.t_rev.values - valid.t_close.values,
                       succ_tr=valid.succ.values, rz_rev=1000*D['tr']['obs'][eps_v, trev_v, 2], ry5=1000*np.abs(D['tr']['obs'][eps_v, trev_v-5, 1])))
PE['cls'] = np.where(PE.arr > 6, 'early', np.where(PE.arr < -3, 'late', 'ok'))
print(PE.groupby('cls').agg(n=('seed', 'size'), mx=('mx', 'median'), my=('my', 'median'), yaw90=('yaw90', 'median'), grasp_w=('grasp_w', 'median'), gap0=('gap0', 'median'), gap0_orig=('gap0_orig', 'median'),
                            w_rec15=('w_rec15', 'median'), w_rec5=('w_rec5', 'median'), lead_tr=('lead_tr', 'median'), rz_rev=('rz_rev', 'median'), ry5=('ry5', 'median'), succ_tr=('succ_tr', 'mean')).round(2).to_string())
print('\ncorrelations with arrival time:', PE[['mx', 'my', 'yaw90', 'grasp_w', 'w_rec15', 'w_rec5', 'lead_tr', 'rz_rev', 'ry5']].corrwith(PE.arr).round(2).to_dict())
print('\nlate states:'); print(PE[PE.cls == 'late'].round(1).to_string(index=False))
print('\nearly states:'); print(PE[PE.cls == 'early'].round(1).to_string(index=False))
```