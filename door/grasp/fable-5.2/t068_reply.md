HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

The emulated output-level relief fails where it matters. It works in the brief jams (target ep6: depth command -26 to -1), but in the long-stuck states of ep5, ep14 and training ep11 the depth command barely moves (-31 to -24, -33 to -31), because the policy's raw joint outputs there are saturated far beyond the clip limit, so adding a correction of order one does not bring them back inside. The closed-reading injection worked in those states because it cuts the push at its source inside the network. So the better idea is to keep that internal injection but restrict it to the part of the network that drives depth motion. I will attribute the injection's effect to individual layer-1 units: for each unit, the change in its activation times its output weights, mapped to gripper-frame depth, sideways and along-handle motion. If the depth effect is carried by units that contribute little to the other two axes, I can inject the network's closed-gripper shift into those units only, which is a pathway-level edit and not an output override. I will print the totals, how concentrated each axis is, and what a simple depth-dominant mask would deliver in the jam states.

```python
def unit_attr(Wd, S, v):
    # per layer-1 unit contribution of injecting v into pre1 (detector fully on), mapped to gripper-frame displacement (mm/step) and a7
    x, pre0, h0, pre1, h1, out = policy_forward(Wd, S)
    dh1 = np.tanh(pre1 + v[None, :]) - np.tanh(pre1)              # (n,256)
    W2 = Wd['W2']
    contrib_arm = dh1[:, :, None] * (0.05 * W2[:7, :].T)[None]    # (n,256,7) joint rad
    cart = 1000 * contrib_arm @ J                                 # (n,256,3) mm/step
    a7c = dh1 * W2[7, :][None]
    return cart.mean(0), a7c.mean(0), out, (out + (dh1 @ W2.T))
v40_ = shift_vec(WRE_, REF_, 0.04)
# base network for attribution: reread weights with unit 61's old contribution folded (use Wnew but detector forced off -> pre1 without injection)
def pre1_off(Wd, S):
    x, pre0, h0, pre1, h1, out = policy_forward(Wd, S)
    g = 0.5 * (1 + h0[:, 61])
    return pre1 - (2 * g)[:, None] * Wd['W1'][:, 61][None, :]
lag_sets = {'tg5': Otg[5][det_tg[5] > 0.5][:60], 'tg14': Otg[14][det_tg[14] > 0.5], 'tg6': Otg[6][det_tg[6] > 0.5], 'tg16': Otg[16][det_tg[16] > 0.5], 'tr11': Otr[11][det_tr[11] > 0.5], 'tr53': Otr[53][det_tr[53] > 0.5],
            'REF+lag(.025,-.039)': with_fingers(REF_[::10], 0.025, -0.039)}
W2n = Wnew['W2']
attr_all = {}
for k_, S in lag_sets.items():
    p1 = pre1_off(Wnew, S)
    dh1 = np.tanh(p1 + v40_[None, :]) - np.tanh(p1)
    cart = 1000 * (dh1[:, :, None] * (0.05 * W2n[:7, :].T)[None]) @ J      # (n,256,3)
    attr_all[k_] = cart.mean(0)
    tot = cart.sum(1).mean(0)
    base_pre = np.tanh(p1) @ W2n.T + Wnew['b2']
    print('%-20s pre-clip arm action base: %s | sum of unit contributions (pre-clip) [x y z] = %s' % (k_, base_pre[:, :7].mean(0).round(1), tot.round(0)))
A_ = np.mean([attr_all[k_] for k_ in ['tg5', 'tg14', 'tg6', 'tg16', 'tr11', 'tr53']], axis=0)       # (256,3) average attribution over jam sets
A_ref = attr_all['REF+lag(.025,-.039)']
print('\ncorrelation of per-unit attributions between recorded jam sets and training reference: x %.2f y %.2f z %.2f' % tuple(np.corrcoef(A_[:, i], A_ref[:, i])[0, 1] for i in range(3)))
order = np.argsort(-np.abs(A_ref[:, 0]))
print('top 20 units by |depth contribution| on the TRAINING reference: unit [x y z] (ref) | [x y z] (jam sets)')
for k in order[:20]:
    print('   unit %3d  [%+6.1f %+6.1f %+6.1f] | [%+6.1f %+6.1f %+6.1f]' % (k, *A_ref[k], *A_[k]))
for nm_, AA in [('ref', A_ref), ('jam', A_)]:
    print('%s: totals [x y z] = %s ; cumulative depth share of top-10/20/40 units: %.2f %.2f %.2f' % (nm_, AA.sum(0).round(1), *(np.abs(AA[order[:n_], 0]).sum() / np.abs(AA[:, 0]).sum() for n_ in (10, 20, 40))))
# candidate masks defined on the TRAINING reference attribution only
for nm_, mask in [('depth-dominant: x>0 and x>=|y|+|z|', (A_ref[:, 0] > 0) & (A_ref[:, 0] >= np.abs(A_ref[:, 1]) + np.abs(A_ref[:, 2]))),
                  ('depth-dominant: x>0 and x>=max(|y|,|z|)', (A_ref[:, 0] > 0) & (A_ref[:, 0] >= np.maximum(np.abs(A_ref[:, 1]), np.abs(A_ref[:, 2]))))]:
    print('mask %-42s n units %3d | ref totals within mask [x y z] %s | jam totals within mask %s' % (nm_, mask.sum(), A_ref[mask].sum(0).round(1), A_[mask].sum(0).round(1)))
```