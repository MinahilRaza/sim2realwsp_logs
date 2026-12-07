HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower, narrower); the policy's grasp sequence is "align → close fingers while still descending → the clamped carton standing on the floor blocks the descent → joint velocities drop → clamp hard and lift", with almost no height feedback on the close command, so the fingers clamp at a height suited to the tall carton, which is the gable of the short one.

The matched-pair patching shows that the difference between "clamp and lift" (training) and "reopen and keep descending" (target miss) is carried by joint_vel (at 10-14 steps after the close command: joint-1 action -1.3 to -1.9, gripper +1.5 to +1.8), i.e. the policy detects the blocked descent through its joint velocities and then clamps and lifts. This means a height-aware close gate fits the policy's own logic: while the fingers stay open the hand keeps descending, and once they clamp the body the existing contact-driven lift follows. The policy's own height dependence of the gripper is just far too weak. I will now look for where this weak height dependence lives: which hidden units (layer 1 and layer 2) change with a consistent ±2 cm vertical displacement of the hand in aligned pre-contact states, and how much each contributes to the gripper output, to see whether a few units carry it and could be strengthened.

```python
Aall = np.concatenate([Atr, Atg])
Xlo, _, _ = displace(Aall, np.array([0, 0, -0.02])); Xhi, _, _ = displace(Aall, np.array([0, 0, 0.02]))
flo = policy_forward(W, Xlo.astype(np.float32)); fhi = policy_forward(W, Xhi.astype(np.float32)); fb = policy_forward(W, Aall.astype(np.float32))
dh1 = (fhi[4] - flo[4]); dh0 = (fhi[2] - flo[2])
c1 = (dh1 * W['W2'][7][None, :]).mean(0)
print('total d grip for +4cm (mean):', (fhi[5][:, 7] - flo[5][:, 7]).mean().round(3), ' sum of unit contributions', c1.sum().round(3))
order = np.argsort(c1)
print('most negative h1 contributions (unit, contrib, mean dh1, W2[7,u], mean h1, std h1):')
for u in order[:12]:
    print(f'   u{u:3d} {c1[u]:+.3f}  dh1 {dh1[:, u].mean():+.3f}  w {W["W2"][7, u]:+.3f}  h1 mean {fb[4][:, u].mean():+.2f} std {fb[4][:, u].std():.2f}')
print('most positive:')
for u in order[-8:]:
    print(f'   u{u:3d} {c1[u]:+.3f}  dh1 {dh1[:, u].mean():+.3f}  w {W["W2"][7, u]:+.3f}  h1 mean {fb[4][:, u].mean():+.2f} std {fb[4][:, u].std():.2f}')
print('cumulative: top-10 negative sum', c1[order[:10]].sum().round(3), 'top-30', c1[order[:30]].sum().round(3), 'all negative', c1[c1 < 0].sum().round(3), 'all positive', c1[c1 > 0].sum().round(3))
# layer-0: which h0 units respond to height, and through which inputs
d0m = dh0.mean(0)
o0 = np.argsort(-np.abs(d0m))
print('h0 units most sensitive to +4cm height (unit, dh0, w_relz, w_milkz, w_eefz, h0 mean, std):')
for u in o0[:15]:
    print(f'   u{u:3d} {d0m[u]:+.3f}  w_relz {W["W0"][u, 2]:+.2f} w_milkz {W["W0"][u, 9]:+.2f} w_eefz {W["W0"][u, 51]:+.2f}  h0 mean {fb[2][:, u].mean():+.2f} std {fb[2][:, u].std():.2f}')
print('norms of W0 columns: relz', np.linalg.norm(W['W0'][:, 2]).round(2), 'milkz', np.linalg.norm(W['W0'][:, 9]).round(2), 'eefz', np.linalg.norm(W['W0'][:, 51]).round(2), 'relx', np.linalg.norm(W['W0'][:, 0]).round(2), 'jvel1', np.linalg.norm(W['W0'][:, 36]).round(2), 'median col norm', np.median(np.linalg.norm(W['W0'], axis=0)).round(2))
print('cosine between W0 columns relz & milkz', (W['W0'][:, 2] @ W['W0'][:, 9] / np.linalg.norm(W['W0'][:, 2]) / np.linalg.norm(W['W0'][:, 9])).round(3), ' relz & eefz', (W['W0'][:, 2] @ W['W0'][:, 51] / np.linalg.norm(W['W0'][:, 2]) / np.linalg.norm(W['W0'][:, 51])).round(3))
```