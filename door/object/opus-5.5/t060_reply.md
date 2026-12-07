HYPOTHESIS: The target handle has a return spring that the training handle lacks. The policy's turning drive depends on inputs that indicate "lever held in the fingers", mainly finger asymmetry/width and the eef-handle offset. Under spring load the lever escapes, those inputs change, and specific hidden units stop driving the turn and the subsequent pull.

The quasi-static test was inconclusive: training has few static states (mostly stuck episode 11) and target static states mix many situations. So I will stop sizing the spring from the data and localise the failure in the network. I will compare second-layer activity in target turning states with their nearest training turning states. Each second-layer unit's contribution to the turning-direction gap is its activation difference times its output weight projected on the turning direction. If a few units carry most of the gap, I will then check which inputs change them using the input swaps (gripper, relative position, handle angle). That gives the components to edit.

```python
xg, p0g, h0g, p1g, h1g, outg = policy_forward(W0, Xtg)
xr, p0r, h0r, p1r, h1r, outr = policy_forward(W0, ref)
W2 = W0['W2'] if isinstance(W0,dict) else load('W2')
w2u = u @ W2[:7]            # each h1 unit's effect on turning-direction output
contrib = (h1g - h1r) * w2u  # (N,256)
mc = contrib.mean(0); order=np.argsort(mc)
print('total gap (u-proj of pre-clip out)', mc.sum().round(3), ' clipped strength gap', (strength(np.clip(outg,-1,1))-strength(np.clip(outr,-1,1))).mean().round(3))
print('top negative contributors:', [(int(i), round(float(mc[i]),3), round(float(h1g[:,i].mean()),2), round(float(h1r[:,i].mean()),2)) for i in order[:12]])
print('top positive contributors:', [(int(i), round(float(mc[i]),3)) for i in order[-5:]])
cum = np.cumsum(mc[order]); print('cum of 5/10/20/40 most negative:', cum[[4,9,19,39]].round(3))
```