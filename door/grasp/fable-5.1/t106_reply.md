HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and the eef reaching the lever; the policy's gripper command oscillates in sign during its own opening window, so a decisive "open" readout from the network's open-window detector units (136 and 250) restores the margin — provided the arm does not simply speed up its approach when it sees the fingers open faster.

Two findings: the hover failures (train ep9, target ep9) are the arm physically blocked ~4.5 cm from the handle with constant commands and no motion — a separate, pre-existing mode my edit does not address; and, importantly, in the opening window the arm pathway reacts to more-open fingers by shifting joints 3 and 5 towards their contact-phase values (+0.41, +0.56, ≈1 natural std), i.e. the arm reads finger opening as "proceed". If that extra motion carries the eef toward the handle, faster fingers would also bring the lever in sooner and eat part of the gained margin. I will estimate a local Jacobian from the recorded data (regress Δeef_pos on Δjoint_pos during the approach, a model of the data only) and map the counterfactual joint-command shift through it: if the eef displacement is mostly along the approach direction (towards the handle) the net margin gain is reduced; if it is lateral/upward, the fix is clean.

```python
from numpy.linalg import lstsq
m = (d_all[:, :-1] > 0.03) & (d_all[:, :-1] < 0.12)
dj = np.diff(fld(otr, 'joint_pos'), axis=1)[m]; de = np.diff(fld(otr, 'eef_pos'), axis=1)[m]
J, *_ = lstsq(dj, de, rcond=None)  # de ≈ dj @ J ; J is 7x3 (data model only)
pred = dj @ J; print('Jacobian fit R2 per axis', (1 - ((de - pred)**2).sum(0) / ((de - de.mean(0))**2).sum(0)).round(3))
# counterfactual arm command shift in the open window -> joint delta per step (cmd*0.05*tracking ~0.13) -> eef shift
m2 = ph_tr['open'] & (otr.reshape(-1, 64)[:, 60] < 0.03)
ob = otr.reshape(-1, 64)[m2]; ob_cf = ob.copy(); ob_cf[:, 60] += 0.01; ob_cf[:, 61] -= 0.01; ob_cf[:, 62] = 0.05; ob_cf[:, 63] = -0.05
a_o = policy_act(W, ob); a_c = policy_act(W, ob_cf)
dcmd = (a_c[:, :7] - a_o[:, :7]).mean(0) * 0.05 * 0.13
deef = dcmd @ J
h2e_mean = ob[:, 10:13].mean(0); unit_to_handle = h2e_mean / np.linalg.norm(h2e_mean)
print('mean handle_to_eef in window', h2e_mean.round(3), ' extra eef motion per step from finger cf (m):', deef.round(5), ' along handle direction:', (deef @ unit_to_handle).round(5))
# baseline eef motion per step in the window
base = (a_o[:, :7].mean(0) * 0.05 * 0.13) @ J
print('baseline eef motion per step (from mean action):', base.round(5), ' along handle direction:', (base @ unit_to_handle).round(5))
# actual mean eef velocity in window
mm = (d_all[:, :-1] > 0.04) & (d_all[:, :-1] <= 0.065) & (gq0[:, :-1] < 0.03)
print('actual mean Δeef per step in window:', np.diff(fld(otr, 'eef_pos'), axis=1)[mm].mean(0).round(5), ' |Δd| per step', -np.diff(d_all, axis=1)[mm].mean().round(5))
```