HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the already thin timing margin between finger opening and the eef reaching the lever, so a finger is still half-open when it meets the lever and jams (finger 0 blocked at 0.023/0.031 in eps 5/14 while the training twins open fully to 0.038); the fix is to make the policy open the fingers earlier in the approach.

Both failing pairs show the same mechanism: timing of the opening onset is identical (~t32), the target fingers lag only 1–3 steps, but at the moment the eef comes within ~3.5 cm finger 0 is still at 0.02–0.03 and gets blocked by the lever, while in training it had just cleared it — the margin is essentially zero even in training (6% failures there). A robust fix is therefore to start the opening at a larger distance (≈10–12 cm instead of ≈7 cm) so the fingers are fully open before the eef can reach the lever; this is an edit of the gripper output pathway only (W2 row 7 / b2[7]), leaving arm actions unchanged. To localize it I decompose a7 into per-unit contributions W2[7,u]·h1_u across phases (far / pre-open / open window / turning / pulling) to find the units that implement the close→open switch and the ones that re-close on the lever; the right units should show a strong negative contribution in the open window and little elsewhere.

```python
W = current_weights()
X = otr.reshape(-1, 64)
x, pre0, h0, pre1, h1, out = policy_forward(W, X)
d_flat = d_all.ravel(); hq_flat = fld(otr, 'handle_qpos')[..., 0].ravel(); hg_flat = fld(otr, 'hinge_qpos')[..., 0].ravel()
phases = {'far': d_flat > 0.12, 'preopen': (d_flat > 0.065) & (d_flat <= 0.12), 'open': (d_flat > 0.04) & (d_flat <= 0.065),
          'turn': (d_flat <= 0.04) & (hq_flat < 1.4) & (hg_flat < 0.05), 'pull': (hq_flat >= 1.4) & (hg_flat < 0.3), 'done': hg_flat >= 0.3}
contrib = h1 * W['W2'][7][None, :]
tab = pd.DataFrame({p: contrib[m].mean(0) for p, m in phases.items()})
tab['w7'] = W['W2'][7]
tab['switch'] = tab['open'] - tab['preopen']
print('phase sizes', {p: int(m.sum()) for p, m in phases.items()})
print('total a7 pre-clip by phase:', {p: round(float(out[m, 7].mean()), 3) for p, m in phases.items()}, 'b2[7]=', W['b2'][7].round(3))
print(tab.sort_values('switch').head(12).round(3))
print(tab.sort_values('switch').tail(6).round(3))
hmean = pd.DataFrame({p: h1[m].mean(0) for p, m in phases.items()})
print('h1 means of top switch units:'); print(hmean.loc[tab.sort_values('switch').head(8).index].round(2))
```