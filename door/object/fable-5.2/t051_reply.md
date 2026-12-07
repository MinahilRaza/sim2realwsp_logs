HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

V1 is reproduced exactly from first principles: the joint map is the average of exact orientation-preserving inverse Jacobians over 3000 training states, weighted by cos² of the handle angle for the horizontal columns and sin² for the vertical one. Now I build the midpoint variant V3: for every sampled state I compute the exact joint change for a 45 mm inward displacement along the lever, evaluate the Jacobian at the midpoint configuration, and average the inverse Jacobians and midpoint joint angles with the same weights. Then I compare V1, V2 and V3 with the self-consistency test (where the true hand ends up when the network sees the habitual state, and how much the commanded Cartesian motion and gripper command differ) in each task phase and door-yaw tercile. V3 is adopted if its placement error in the approach drops to about 1-2 mm and the turn phase gets no worse.

```python
# midpoint-Jacobian joint map (V3)
q_hab_b = Ob[:, 14:21]
q_true_b = ik_displace(q_hab_b, -0.045 * lb)             # true hand 45 mm inward along the lever (orientation kept)
q_mid_b = 0.5 * (q_hab_b + q_true_b)
Jmid, _, _ = jac6(q_mid_b)
Jp_mid = np.linalg.pinv(Jmid)[:, :, :3]
wc_ = np.cos(Ob[:, 13]) ** 2; ws_ = np.sin(Ob[:, 13]) ** 2
A_v3 = np.c_[(Jp_mid[:, :, :2] * wc_[:, None, None]).sum(0) / wc_.sum(), (Jp_mid[:, :, 2] * ws_[:, None]).sum(0) / ws_.sum()]
Qxy3 = (q_mid_b * wc_[:, None]).sum(0) / wc_.sum(); Qz3 = (q_mid_b * ws_[:, None]).sum(0) / ws_.sum()
G_V3 = G_from_A(A_v3, Qxy3, Qz3)
print("A_v3\n", A_v3, "\n|A_v3 - A_v1| max", np.abs(A_v3 - A_v1).max())
# phases (training rollouts, successful episodes)
d_tr = np.linalg.norm(obs_trn[:, :, 10:13], axis=-1); q_tr_ = obs_trn[:, :, 13]; h_tr_ = obs_trn[:, :, 6]
yaw_ep = np.arctan2(LEV[:, 0, 1], LEV[:, 0, 0]); yaw_ep = yaw_ep - np.median(yaw_ep)
print("LEV unit?", np.linalg.norm(LEV[0, 0]), "NRM unit?", np.linalg.norm(NRM[0, 0]), "yaw range", yaw_ep.min(), yaw_ep.max())
near_m = (d_tr > 0.02) & (d_tr < 0.10) & (np.abs(q_tr_) < 0.05) & (h_tr_ < 0.02)
yq = np.quantile(yaw_ep, [0, 1/3, 2/3, 1])
PH = {}
for k_ in range(3):
    PH[f'near approach yaw tercile {k_}'] = near_m & ((yaw_ep >= yq[k_]) & (yaw_ep <= yq[k_ + 1]))[:, None]
PH['contact/early turn (0.02<q<0.3)'] = (q_tr_ > 0.02) & (q_tr_ < 0.3) & (h_tr_ < 0.03)
PH['turn (0.3<q<1.1,h<0.05)'] = (q_tr_ > 0.3) & (q_tr_ < 1.1) & (h_tr_ < 0.05)
PH['release (q>1.1,h<0.05)'] = (q_tr_ > 1.1) & (h_tr_ < 0.05)
PH['pull (0.05<h<0.3)'] = (h_tr_ > 0.05) & (h_tr_ < 0.3)
PH['hold (h>0.3)'] = h_tr_ > 0.3
PH['reach (d>0.10)'] = (d_tr > 0.10) & (np.abs(q_tr_) < 0.02)
SAMP = {}
for k_, mk in PH.items():
    ix_ = sample_phase(mk & suc_tr[:, None], n=600, seed=1)
    SAMP[k_] = (obs_trn[ix_[:, 0], ix_[:, 1]].astype(np.float64), LEV[ix_[:, 0], ix_[:, 1]], NRM[ix_[:, 0], ix_[:, 1]])
CG3 = {'V1': (A_v1, G_V1), 'V2': (A_v2, G_V2), 'V3': (A_v3, G_V3)}
def report3(CGd, Lm=L4, cm=c4):
    for tag, (O_, l_, n_) in SAMP.items():
        for cn_, (Aq_, G_) in CGd.items():
            r_ = self_consistent(Aq_, G_, Lm, cm, O_, l_, n_)
            print(f'  {tag:34s} {cn_:3s}: hand moved along {r_["along"]:6.1f} [sd {r_["along_sd"]:3.1f}] normal {r_["normal"]:5.1f} up {r_["up"]:5.1f} mm | cmd mismatch rms {r_["res"]:4.1f} (along {r_["dv_l"]:+5.1f} normal {r_["dv_n"]:+5.1f} up {r_["dv_u"]:+5.1f}) mm/step | a7 diff {r_["da7"]:+.2f} (abs {r_["abs_da7"]:.2f}) | joint-act rms {r_["act_rms"]:.3f}')
report3(CG3)
```