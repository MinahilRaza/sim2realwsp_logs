HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

Unexpected: candidate 3 differs from candidate 2 at 1288 target-arm0 steps, including states where the finger qpos is 0.037 (clearly "open"), where the new unit should be +1 and the gate unchanged. Something in the construction is off — possibly observation clipping of the normalized finger qpos (if sd[65] is small the normalized value may hit clip_obs), or the gate's bias arithmetic. I will inspect, at a differing state, the six unit activations, the gate pre-activation, the normalized input x[65], and NORM's clip value.

```python
idx_ = np.argwhere(((g0_tg>0)!=(g0_tg3>0))); e,t = idx_[0]
o = O_tg[e,t][None]
x_, pre0_, h0_, pre1_, h1_, out_ = policy_forward(W3, o)
x2_, pre0b, h0b, pre1b, h1b, outb = policy_forward(Wcur, o)
units3 = [A0,B0,C0,Cp0,LU,Q0u]
print('state e,t',e,t,'gq',O_tg[e,t,65],'x65',x_[0,65],'clip_obs', NORM.get('clip_obs', None) if isinstance(NORM,dict) else NORM)
print('cand3 units',np.round(h0_[0,units3],3),'gate pre',np.round(pre1_[0,G0],3),'h',np.round(h1_[0,G0],3))
print('cand2 units',np.round(h0b[0,units3[:5]],3),'gate pre',np.round(pre1b[0,G0],3),'h',np.round(h1b[0,G0],3))
print('W1 row G0 cand3 nonzero:', np.nonzero(W3['W1'][G0])[0], W3['W1'][G0][np.nonzero(W3['W1'][G0])[0]], 'b1', W3['b1'][G0])
print('W1 row G0 cand2 nonzero:', np.nonzero(Wcur['W1'][G0])[0], Wcur['W1'][G0][np.nonzero(Wcur['W1'][G0])[0]], 'b1', Wcur['b1'][G0])
print('mu65 sd65', mu[65], sd[65], ' W0 Q0u col65', W3['W0'][Q0u,65], 'b0', W3['b0'][Q0u], 'pre', pre0_[0,Q0u])
```