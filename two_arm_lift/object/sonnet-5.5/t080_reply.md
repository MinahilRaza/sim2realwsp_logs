HYPOTHESIS: The 1.2x larger target pot puts the handle bar 2.8 cm higher (and 1.4 cm farther out). The policy's early feedforward descent, calibrated for the training bar height, brings the fingers to bar height while still inward, so they land on the bar or rim. Its joint-configuration height set point then keeps pressing them there and later holds the pot 2.8 cm too low.

Run 79 confirmed all three edits leave training approaches exactly unchanged in the model. However, the drive edit B barely changes the target approach: crossing at step 12.5/15.8, against 22.5/29.6 for the equivalent output bias in run 69. Yet its hold-height effect (+2.1 cm) is close to expected.

So either the unit-based drive is weaker than intended during the approach, or the mean-ablation of units 7 and 150 changes the target approach in the opposite direction. I'll debug this directly on target observations. I'll compare WB's joint actions with the original actions plus the intended drive vector, at the episode start and during the approach. I'll also check the gate unit's value and the effect of the ablation alone. The cause tells me whether to fix the construction or to choose different units.

```python
O0 = tg['obs'][:, [0,5,10,15]].reshape(-1,119)
_,_,H0b,_,H1b,outb = policy_forward(WB, O0)
print('gate h0[7] mean', H0b[:,7].mean().round(3), 'h1[150] mean', H1b[:,150].mean().round(3))
a_orig = policy_act(Wc, O0); a_B = policy_act(WB, O0)
drive = np.zeros(16)
for r,amp in ((0,0.42),(1,0.60)): drive[8*r:8*r+7] = amp*Jz[r]/np.abs(Jz[r]).max()
a_intended = np.clip(a_orig + drive, -1, 1)
# ablation-only weights (units 7,150 mean-ablated, no new pathway)
Wab = {k:v.copy() for k,v in Wc.items()}
_,_,H0s_,_,H1s_,_ = policy_forward(Wc, Os)
Wab['b1'] += Wab['W1'][:,7]*H0s_[:,7].mean(); Wab['W1'][:,7]=0
Wab['b2'] += Wab['W2'][:,150]*H1s_[:,150].mean(); Wab['W2'][:,150]=0
a_ab = policy_act(Wab, O0)
for r in (0,1):
    s = slice(8*r,8*r+7); Jr = J0 if r==0 else J1
    zc = lambda a: ((0.05*a[:,s])@Jr)[:,2].mean()
    print(f'robot{r}: cmd z orig {zc(a_orig):+.4f} | intended {zc(a_intended):+.4f} | WB {zc(a_B):+.4f} | ablation-only {zc(a_ab):+.4f}')
    print('   mean |a_B - a_intended| arm', np.abs(a_B[:,s]-a_intended[:,s]).mean().round(3), ' frac orig arm actions saturated', (np.abs(a_orig[:,s])>0.99).mean().round(2))
print('drive vec r0', drive[0:7].round(2), 'r1', drive[8:15].round(2))
```