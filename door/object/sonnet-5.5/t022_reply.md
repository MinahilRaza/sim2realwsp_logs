HYPOTHESIS: The target handle turns with more resistance (or the grip slips on it), so the policy's push stalls the handle in the 0.5-1.0 rad range, and the policy's own push commands there are about half the training level.

Run 11 showed that the handle passes 0.4-0.6 rad at the same time in both environments, but the target spends 27 steps there against 15, with similar joint velocities. The handle therefore lags the arm. In the target the fingers have also clamped to 0.022 (training 0.035), and the grip site sits further from the handle. I'll now look at how the policy forms its arm commands by phase (reach, turn, pull), including saturation. I'll also find which hidden units account for the weaker target push, to see whether an output-gain edit can be targeted at them.

```python
W = current_weights()
def phase_stats(O, eps, name):
    out = policy_forward(W, O[eps].reshape(-1,64))[-1].reshape(len(eps),500,8)
    for lo,hi,pn in [(0,60,'reach'),(60,130,'turn'),(130,250,'pull')]:
        a = out[:,lo:hi,:7]
        print(name,pn,'pre-clip mean|a| %.3f  frac>1 %.3f'%(np.abs(a).mean(), (np.abs(a)>1).mean()), 'mean', a.mean((0,1)).round(2))
phase_stats(O_tr, succ_tr, 'TRAIN')
phase_stats(O_tg, list(range(20)), 'TARGET')
r_tr = policy_forward(W, O_tr[succ_tr][:,100:160].reshape(-1,64))
r_tg = policy_forward(W, O_tg[:,100:160].reshape(-1,64))
h1_tr, h1_tg = r_tr[4], r_tg[4]
W2 = load('W2')
dm = h1_tg.mean(0)-h1_tr.mean(0)
contrib = W2[:7,:] * dm[None,:]
print('total arm action diff (target-train) from h1 diff:', contrib.sum(1).round(2))
imp = np.abs(contrib).sum(0)
top = np.argsort(-imp)[:12]
for j in top: print('unit',j,'dh %.2f'%dm[j],'h1_tr %.2f h1_tg %.2f'%(h1_tr[:,j].mean(),h1_tg[:,j].mean()),'W2 arm',W2[:7,j].round(2))
print('share of top-12 units in |contrib| sum: %.2f'%(imp[top].sum()/imp.sum()))
```