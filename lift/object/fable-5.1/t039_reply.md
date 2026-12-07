HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on / pinching the top of the wider cube because the policy closes at a height learned for the smaller cube with a lateral offset along the finger axis.

The largest per-step changes are all in output 1 (joint 2, the main lift joint) at the grasp→lift transition in episodes with wide (diagonal) grasps: the fingers have already closed on the cube (opening constant at 5.5-6.1 cm) but the original policy still pushes down or hesitates, whereas the edited policy lifts — exactly the intended effect of reading the wider opening as "holding". Premature-lift steps during finger closing rise only marginally (31%→33% train, 18%→25% of the 121 target closing steps, +0.0002 m/step), negligible against the ~0.5 cm/step finger closing speed. To document the components involved, I will attribute the common-mode finger effect and the lift drive to individual first-layer units on target hover states (linearised propagation through the network), listing the units that carry the untrained common-mode response to the lift joints, and check how many units the edit materially affects; a compact set of finger-driven units feeding joint 2/4 would confirm the mechanism I am correcting.

```python
X = normalize(O_hover_tg); x_, pre0, h0, pre1, h1, out = policy_forward(W, O_hover_tg)
cm = (X[:,56]+X[:,57])            # common-mode finger input
w_cm = (W0o[:,56]+W0o[:,57])/2    # per-unit common-mode weight (pre0 = w_cm*cm + w_as*(x56-x57) + ...)
# linearised effect of removing the common mode on vz: dpre0 = -w_cm*cm ; dh0 = (1-h0^2) dpre0 ; dh1 = (1-h1^2) W1 dh0 ; da = W2 dh1 ; vz = (a*ktrack)@J[2]
lift_vec = (W['W2'][:7].T * ktrack) @ J[2]      # (256,) mapping h1 -> vz
dpre0 = -w_cm[None,:]*cm[:,None]
g1 = (1-h1**2) * lift_vec[None,:]                 # dvz/dpre1
dvz_per_unit = ((g1 @ W['W1']) * (1-h0**2) * dpre0)   # (n,256): contribution of each h0 unit
contrib = dvz_per_unit.mean(0)
order = np.argsort(-np.abs(contrib))[:10]
print('total linearised dvz from removing finger common mode: %.5f (actual edit A gave +0.00015)' % contrib.sum())
print('top h0 units by |contribution|: unit, contribution, w_cm, w_antisym, mean h0 (target hover), mean h0 (train hover), mean h0 (approach)')
h0_tr = policy_forward(W, O_hover_tr)[2].mean(0); h0_ap = policy_forward(W, appr_tr)[2].mean(0)
for u in order:
    print('  %3d  %+.5f  w_cm %+.3f  w_as %+.3f  h0: tg %+.2f tr %+.2f ap %+.2f' % (u, contrib[u], w_cm[u], (W0o[u,56]-W0o[u,57])/2, h0[:,u].mean(), h0_tr[u], h0_ap[u]))
print('units with |contribution| > 10%% of max: %d ; share of top-10: %.2f' % ((np.abs(contrib)>0.1*np.abs(contrib).max()).sum(), np.abs(contrib[order]).sum()/np.abs(contrib).sum()))
# lift drive units: which h1 units contribute most to vz in hover (orig)
c1 = (h1 * lift_vec[None,:]).mean(0); o1 = np.argsort(-np.abs(c1))[:8]
print('top h1 units for lift command (target hover):', [(int(u), round(float(c1[u]),5)) for u in o1])
```