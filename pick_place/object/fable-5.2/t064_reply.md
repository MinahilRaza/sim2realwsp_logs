HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; this bites hardest for far cartons, where the hand arrives steeply tilted and one pad sits higher.

The pad-height test supports the mechanism but does not call for a more complicated gate. In the target the higher pad is between 0.7 cm above and 0.6 cm below the top at first touch in all ten failures, and 0.9-2.5 cm below it in all ten successes. The grip-site height separates them just as cleanly (failures 0.1-1.4 cm below the top, successes 1.7-3.0 cm). In training the first touch can be near the top and still succeed, because the tall carton tolerates it and the grasp then forms 1.5-3 cm below the top. So the rule for the short carton is that the first touch must come at least about 1.7 cm below the top. A release 1.4 cm below the top would sit right at that edge, so I will put it lower: about 1.7 cm below the top (4.1 cm above the origin in the target), with gate strength 10. That is the saved gate with a stronger hold. The physical lower stop near 2.7-3.0 cm leaves about a centimetre of room. Before rebuilding I will re-verify the choice of the two repurposed units by measuring, for every unit in both hidden layers, how much mean-ablating it changes the actions on recorded states.

```python
rs_ = np.random.RandomState(5)
S_all = np.concatenate([tr['obs'].reshape(-1,64), tg['obs'].reshape(-1,64)]).astype(np.float64)
S = S_all[rs_.choice(len(S_all), 8000, replace=False)]
x_, pre0_, h0_, pre1_, h1_, out_ = policy_forward(Worig, S)
a0 = np.clip(out_, -1, 1)
W1o, b1o, W2o, b2o = Worig['W1'], Worig['b1'], Worig['W2'], Worig['b2']
m0_ = h0_.mean(0); m1_ = h1_.mean(0)
# layer-2 units: effect of mean-ablating unit j on outputs is exact and cheap
imp1 = np.zeros(256); imp1max = np.zeros(256)
for j in range(256):
    dout = np.outer(h1_[:,j]-m1_[j], W2o[:,j])
    da = np.clip(out_ - dout, -1, 1) - a0
    imp1[j] = np.sqrt((da**2).mean()); imp1max[j] = np.abs(da).max()
imp0 = np.zeros(256); imp0max = np.zeros(256)
for j in range(256):
    pre1n = pre1_ - np.outer(h0_[:,j]-m0_[j], W1o[:,j])
    outn = np.tanh(pre1n) @ W2o.T + b2o
    da = np.clip(outn,-1,1) - a0
    imp0[j] = np.sqrt((da**2).mean()); imp0max[j] = np.abs(da).max()
o0 = np.argsort(imp0); o1 = np.argsort(imp1)
print('layer-1 (h0) units by ablation effect, least first:', [(int(j), round(float(imp0[j]),4), round(float(imp0max[j]),3)) for j in o0[:8]])
print('   unit 229: rank %d of 256, rms %.4f, max %.3f | median unit rms %.4f'%(int(np.where(o0==229)[0][0]), imp0[229], imp0max[229], np.median(imp0)))
print('layer-2 (h1) units by ablation effect, least first:', [(int(j), round(float(imp1[j]),4), round(float(imp1max[j]),3)) for j in o1[:8]])
print('   unit 190: rank %d of 256, rms %.4f, max %.3f | median unit rms %.4f'%(int(np.where(o1==190)[0][0]), imp1[190], imp1max[190], np.median(imp1)))
print('means used in cand_C match recomputed? m0[229] %.4f vs %.4f ; m1[190] %.4f vs %.4f'%(m0[229], m0_[229], m1[190], m1_[190]))
```