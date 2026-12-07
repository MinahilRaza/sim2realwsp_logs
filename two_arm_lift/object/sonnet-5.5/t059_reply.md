HYPOTHESIS: The 1.2x larger target pot raises the handle bar and rim by 2.8 cm and moves the bar 1.4 cm outward. The policy's trained, velocity-driven descent reaches the higher bar or rim before its horizontal feedback has brought the gripper over the bar, so the fingers land on top.

Run 58 showed the grip site points straight down, but the finger axis relative to the pot's radial direction varies a lot by episode (robot1 -56 ± 43° at grasp; robot0 bimodal). A precise contact criterion is therefore impractical. I'll compare candidate edits on two simpler model quantities:
- clearance when the gripper first comes within 2 cm radially of the bar (training 2.9-3.7 cm, original target 0.7 / -1.2 cm);
- whether it still reaches bar height.

The fix I want to compare is "approach more cautiously in z", which slows the descent so horizontal alignment finishes before the fingers reach bar height. There are two ways to write it into the weights. One is a z-only rescaling of each arm's output block (W2 rows), keeping the horizontal motion unchanged, either for all units or only for approach-specific hidden units. The other is a constant upward output bias.

This run identifies, among last-layer units, those active mainly during the approach that drive the descent. That tells me whether a phase-specific unit rescaling is feasible.

```python
Wc = current_weights()
def z_contrib_cols(W2, r):
    # z-motion produced per unit of h1 via arm r's output rows (commanded step, m)
    Jr = J0 if r==0 else J1
    return (0.05*W2[8*r:8*r+7,:]).T @ Jr[:,2]     # (256,)
_,_,_,_,H1_tr,_ = policy_forward(Wc, tr['obs'].reshape(-1,119))
H1_tr = H1_tr.reshape(100,500,256)
ph = tr['phases']
for r in (0,1):
    zc = z_contrib_cols(Wc['W2'], r)
    appr = np.zeros((100,500),bool); 
    for e in range(100):
        gf = tr['phase_first_step'][e,2+r]; gf = gf if gf>=0 else 60
        appr[e,:max(gf,1)] = True
    appr[:,60:] = False
    held = ph[...,2+r] & ph[...,4]
    Ha = H1_tr[appr]; Hh = H1_tr[held]
    contrib_a = Ha.mean(0)*zc; contrib_h = Hh.mean(0)*zc
    print(f'robot{r}: total z-cmd approach {contrib_a.sum()+ (0.05*Wc["b2"][8*r:8*r+7])@(J0 if r==0 else J1)[:,2]:.4f}, held {contrib_h.sum()+(0.05*Wc["b2"][8*r:8*r+7])@(J0 if r==0 else J1)[:,2]:.4f}')
    order = np.argsort(contrib_a)[:12]
    print('  most descent-driving units in approach: unit, mean h approach, mean h held, z contrib appr, z contrib held')
    for u in order: print(f'   {u:3d} {Ha[:,u].mean():+.2f} {Hh[:,u].mean():+.2f} {contrib_a[u]:+.4f} {contrib_h[u]:+.4f}')
```