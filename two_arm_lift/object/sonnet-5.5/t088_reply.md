HYPOTHESIS: The target pot is scaled 1.2x, so its handles sit 2.8 cm higher and 1.4 cm farther out. The policy's feedforward approach path, which is fixed in absolute space, reaches bar height about 10 steps early while still about 6 cm inward, and lands on the bar top or rim.

The oracle test shows that an additive upward drive does reshape the modelled approach, despite saturation.
- **Ungated, amplitude 0.5:** z20 rises from +0.9 to +3.4 cm and robot0's crossing radius improves from -5.8 to -4.0 cm. Pst falls from 0.29/0.36 to 0.24/0.30, with about 5% hovering.
- **Amplitude ≥ 1 with a constant gate:** hovering is near total. The drive has to switch off near the handle.
- **Gated on horizontal distance (dxy), amplitude 1.0, up+out direction:** this gives the best crossing (Pst 0.08/0.14), but with 45%/20% hover inside the 61-step model horizon.

This contradicts run 85, where B (a gated drive with nearly the same amplitude, 0.42/0.60) changed z20 by only 0-0.5 cm. Either B does not deliver its drive on these states or the two evaluations differ. On early target states I will compare B's action change against the intended drive, along with the gate units' values. That decides whether B's construction is faulty (and fixable) or my oracle comparison is flawed.

```python
Oe = tg['obs'][:, :30].reshape(-1,119)
aO = policy_act(orig, Oe); aB = policy_act(WB, Oe)
_,_,H0b_,_,H1b_,_ = policy_forward(WB, Oe)
print('cue mean', cue(Oe).mean(), 'h0[7]', H0b_[:,7].mean(), 'h1[150]', H1b_[:,150].mean())
for r in (0,1):
    sl_ = slice(8*r, 8*r+7)
    intended = np.clip(aO[:, sl_] + 0.42*(1 if r==0 else 0.6/0.42)*Jz[r]/nzz[r], -1, 1)
    print(f'r{r} mean aB-aO', np.round((aB[:,sl_]-aO[:,sl_]).mean(0),3))
    print(f'r{r} mean intended-aO', np.round((intended-aO[:,sl_]).mean(0),3))
print('W2 col150 r0', np.round(WB['W2'][0:7,150],3), 'b2 diff', np.round((WB['b2']-orig['b2'])[0:7],3))
print('model_rollout src head:'); print(inspect.getsource(model_rollout)[:1500])
```