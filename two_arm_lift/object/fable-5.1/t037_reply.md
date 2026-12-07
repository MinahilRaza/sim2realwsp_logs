HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing (pre-clip +2.3…+3.8) that gives the speed-limited lateral servo only ~12 steps before the fingertips reach rim level in the target (vs ~22 in training), so the gripper lands on the loop/rim 4-8 cm inside the bar and wedges.

No perception shift delays the crossing in the surrogate (crossing stays at t≈12-16, inward ≈ 41-50 mm), confirming the bottleneck is the open-loop descent speed relative to the joint-speed-limited lateral motion; the fix must reduce the shoulder's saturated "down" command during the approach without weakening the hold-phase servo (which carries the pot load). I will therefore look inside the output layer: for the shoulder rows (out[1], out[9]) I will compute each h1 unit's contribution W2[row,u]·h1_u averaged over the approach window (t<25) and the lift/hold window (t>100) in successful training episodes. Units that push the shoulder down during the approach but contribute little in the hold are the ones carrying the open-loop swing; scaling them down is a targeted, evidence-based edit whose effect I can then check with the surrogate (crossing offsets) and with hold-phase forward passes (action change should be small).

```python
succ_eps=[e for e in range(100) if tr['success'][e]]
contrib_app=np.zeros((2,256)); contrib_hold=np.zeros((2,256)); n_app=0; n_hold=0
h1_app=np.zeros(256); h1_hold=np.zeros(256)
for e in succ_eps[:40]:
    x,pre0,h0,pre1,h1,out = policy_forward(Wd, O_tr[e])
    for i,row in enumerate([1,9]):
        contrib_app[i] += (Wd['W2'][row][None,:]*h1[:25]).sum(0); contrib_hold[i] += (Wd['W2'][row][None,:]*h1[100:500]).sum(0)
    h1_app += h1[:25].sum(0); h1_hold += h1[100:500].sum(0); n_app+=25; n_hold+=400
contrib_app/=n_app; contrib_hold/=n_hold; h1_app/=n_app; h1_hold/=n_hold
for i,row in enumerate([1,9]):
    print(f'out[{row}]: bias {Wd["b2"][row]:+.2f}; sum contrib approach {contrib_app[i].sum():+.2f}, hold {contrib_hold[i].sum():+.2f}')
    order=np.argsort(-contrib_app[i])[:15]
    print('  top approach-positive units: ' + ', '.join(f'u{u}:{contrib_app[i][u]:+.2f}/{contrib_hold[i][u]:+.2f}(h1 {h1_app[u]:+.2f}/{h1_hold[u]:+.2f})' for u in order))
    sel = contrib_app[i] - contrib_hold[i]
    order2=np.argsort(-sel)[:15]
    print('  top approach-minus-hold units: ' + ', '.join(f'u{u}:{contrib_app[i][u]:+.2f}/{contrib_hold[i][u]:+.2f}' for u in order2))
```