HYPOTHESIS: The target handle lever is shorter (about 105 mm instead of 150 mm, ending about 20 mm before the handle site) and lower on top, while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 37 shows where the constant-Jacobian approximation is weak. For most joints the exact joint shift for a 45 mm along-lever move varies smoothly with handle angle and both composites follow it within about 0.2 sigma. The two wrist joints with very narrow input distributions (joint index 4, sigma 0.052 rad; joint index 6, sigma 0.021 rad) are different: their exact shifts swing by 1-3 sigma between the approach, the start of the turn and the hold, with large within-bin scatter (0.3 and 0.7 sigma). The composites miss them by up to 2 sigma, in different places for V1 and V2. Before adding any more structure I need to know whether the network actually cares about those two inputs. I will measure the action change for a one-sigma consistent perturbation of each joint's angle, cos and sin inputs, by phase, and check how much of the wrist-joint shift is explained by the arm configuration itself.

```python
def joint_sens(O, j, nsig=1.0):
    O2 = O.copy(); dq = nsig * sig[14 + j]
    O2[:, 14 + j] += dq; O2[:, 21 + j] = np.cos(O2[:, 14 + j]); O2[:, 28 + j] = np.sin(O2[:, 14 + j])
    tw0, a0 = twist_net(W, O)
    a = policy_act(W, O2); J, _, _ = jac6(O[:, 14:21]); tw = np.einsum('nij,nj->ni', J, 0.05 * a[:, :7])
    return np.sqrt(((tw[:, :3] - tw0[:, :3]) ** 2).sum(1).mean()) * 1000, np.abs(a[:, 7] - a0[:, 7]).mean()
print('command change (mm/step rms) and |d a7| for a +1 sigma change of each joint input (angle, cos, sin together)')
for pname, mask in phases2.items():
    sel = sample_phase(mask & succ_mask, n=800); O = obs_tr[sel[:, 0], sel[:, 1]]
    res = [joint_sens(O, j) for j in range(7)]
    print(f'  {pname:38s} cmd: ' + ' '.join(f'{r[0]:5.1f}' for r in res) + '   | a7: ' + ' '.join(f'{r[1]:.2f}' for r in res))
# separate sensitivity to the three encodings of joint 6 and joint 4
def enc_sens(O, j, which):
    O2 = O.copy(); dq = sig[14 + j]
    if which == 'pos': O2[:, 14 + j] += dq
    if which == 'cos': O2[:, 21 + j] = np.cos(O[:, 14 + j] + dq)
    if which == 'sin': O2[:, 28 + j] = np.sin(O[:, 14 + j] + dq)
    a0 = policy_act(W, O); a = policy_act(W, O2)
    return np.sqrt(((a - a0)[:, :7] ** 2).sum(1).mean())
sel = sample_phase(phases2['turn (0.1<q<1.4,h<0.05)'] & succ_mask, n=800); O = obs_tr[sel[:, 0], sel[:, 1]]
for j in (3, 4, 6):
    print(f'joint {j}: action change rms from angle input {enc_sens(O, j, "pos"):.3f}, cos input {enc_sens(O, j, "cos"):.3f}, sin input {enc_sens(O, j, "sin"):.3f}   (sigma of cos {sig[21+j]:.4f}, sin {sig[28+j]:.4f})')
# what explains the wrist-joint shifts? correlation of exact dq (joints 4, 6) with arm joint angles and handle angle on hinge<0.05 states
mm = hb < 0.05
feat = np.c_[Ob[mm, 14:21], qb[mm]]
for j in (4, 6):
    cors = [np.corrcoef(feat[:, k], dq_exact[mm, j])[0, 1] for k in range(8)]
    print(f'exact shift of joint {j} (45 mm along lever): corr with joint angles 0..6 and handle q:', np.round(cors, 2))
```