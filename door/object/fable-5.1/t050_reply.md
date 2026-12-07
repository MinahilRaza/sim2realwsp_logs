HYPOTHESIS: The target handle resists turning and lags at contact; the policy detects contact/lever motion through joint_acc, joint_vel and finger-position signals, so in the target these inputs carry a different signature, the gripper command flips positive, the fingers close (nothing holds them open since the eef is at the lever tip), and the policy's push — conditioned on open fingers and a training-like eef–lever offset — collapses before the latch-release angle.

The contact-window analysis shows the policy's action change in the first 0.5 s after contact is driven by joint_acc (1.15 std deviation, explains 0.16 of the 0.30 action difference), gripper features (0.155; and 0.40 of the 0.52 a7 difference) and joint_vel (0.14); the slowly varying geometric inputs play no role yet. So the cascade starts with fast signals and the gripper. Now I move inside the network: for turn-phase states I compute h1 in training vs target, rank units by (mean h1 difference) × (W2 projection on the push direction) to find the units carrying the push deficit, and for the top units find their dominant h0 sources and input features (via W1 and W0 columns, weighting by typical activations). This should reveal whether a few identifiable units ("gripper-open gate", "contact detector") mediate the suppression; if so, I can edit those specific pathways instead of global gains.

```python
X_tr = Ptr; X_tg = Ptg
_,pre0_tr,h0_tr,pre1_tr,h1_tr,out_tr = policy_forward(W, X_tr)
_,pre0_tg,h0_tg,pre1_tg,h1_tg,out_tg = policy_forward(W, X_tg)
W2=W['W2']; w_push = push_dir @ W2[:7]      # (256,) contribution of each h1 unit to push
dh1 = h1_tg.mean(0)-h1_tr.mean(0)
contrib = dh1*w_push
order=np.argsort(contrib)
print('total push deficit (pre-clip proj) %.2f ; sum of unit contribs %.2f'%(push(out_tg).mean()-push(out_tr).mean(), contrib.sum()))
print('top 15 h1 units reducing push: unit, dh1, w_push, contrib, mean h1 tr/tg')
for u in order[:15]: print(f'{u:3d} dh1 {dh1[u]:+.2f} w {w_push[u]:+.2f} contrib {contrib[u]:+.3f}  h1 tr {h1_tr[:,u].mean():+.2f} tg {h1_tg[:,u].mean():+.2f}  W2[7,u] {W2[7,u]:+.2f}')
print('cumulative contrib of top 10/20/40:', contrib[order[:10]].sum().round(2), contrib[order[:20]].sum().round(2), contrib[order[:40]].sum().round(2))
# h0 level: same analysis through W1 for the push-reducing h1 units
W1=W['W1']; dh0=h0_tg.mean(0)-h0_tr.mean(0)
# effective linear influence of h0 on push: w_push @ (diag(1-h1^2) W1) approx with mean gain
gain1 = 1-np.mean(np.concatenate([h1_tr,h1_tg]),0)**2
w_push_h0 = (w_push*gain1) @ W1   # (256,)
contrib0 = dh0*w_push_h0; order0=np.argsort(contrib0)
print('top 15 h0 units reducing push:')
W0=W['W0']; names=np.array([n for n,s in OBS_FIELDS.items() for _ in range(s.stop-s.start)] if isinstance(list(OBS_FIELDS.values())[0],slice) else None)
for u in order0[:15]:
    row=W0[u]; dx=(normalize(X_tg).mean(0)-normalize(X_tr).mean(0)); c=row*dx; top=np.argsort(-np.abs(c))[:4]
    print(f'{u:3d} dh0 {dh0[u]:+.2f} w {w_push_h0[u]:+.2f} contrib {contrib0[u]:+.3f} | top input drivers of dh0:', [(int(k), round(float(c[k]),2)) for k in top])
print('cumulative top 10/20/40 h0:', contrib0[order0[:10]].sum().round(2), contrib0[order0[:20]].sum().round(2), contrib0[order0[:40]].sum().round(2), 'total', contrib0.sum().round(2))
```