The handle passes 0.4-0.6 rad at the same time in both (t≈83), but the target spends 27 steps there against 15. Joint velocities are similar in the two environments (v0≈0.10, v1≈0.13), so the arm moves as fast but the handle lags it: the grip slips or the handle resists more. In the target the fingers have also clamped to a constant 0.022 on the handle (training: 0.035), and the grip site sits 1 cm further from the handle in y. The three successful target episodes (1, 19, and partly 7) are the ones where the handle did not stall in the 0.5-1.0 range. So push strength through the middle of the turn is the bottleneck. I'll now see how the policy forms its arm commands by phase (pre-clip output, saturation, unit contributions), to find which hidden units generate the push and whether they are less active in the target.

```python
def phase_stats(O, A, eps, name):
    out = policy_forward(W, O[eps].reshape(-1,64))[-1].reshape(len(eps),500,8)
    for lo,hi,pn in [(0,60,'reach'),(60,130,'turn'),(130,250,'pull')]:
        a = out[:,lo:hi,:7]
        print(name,pn,'pre-clip mean|a| %.3f  frac>1 %.3f'%(np.abs(a).mean(), (np.abs(a)>1).mean()), 'mean', a.mean((0,1)).round(2))
phase_stats(O_tr, A_tr, succ_tr, 'TRAIN')
phase_stats(O_tg, A_tg, list(range(20)), 'TARGET')
# hidden unit activations in the turn window, train-success vs target
_,_,_,_,h1_tr,_ = policy_forward(W, O_tr[succ_tr][:,100:160].reshape(-1,64))
_,_,_,_,h1_tg,_ = policy_forward(W, O_tg[:,100:160].reshape(-1,64))
W2 = load('W2'); 
dm = h1_tg.mean(0)-h1_tr.mean(0)
# contribution to the arm action (sum over joints 0..6 weighted by train mean action sign) of each unit difference
mean_tr_act = policy_forward(W, O_tr[succ_tr][:,100:160].reshape(-1,64))[-1][:,:7].mean(0)
contrib = (W2[:7,:] * dm[None,:])   # change in arm outputs due to unit activation difference
tot = contrib.sum(1)
print('total action diff (target-train) from h1 diff:', tot.round(2), ' b2 same')
imp = np.abs(contrib).sum(0)
top = np.argsort(-imp)[:12]
for j in top: print('unit',j,'dh %.2f'%dm[j],'h1_tr %.2f h1_tg %.2f'%(h1_tr[:,j].mean(),h1_tg[:,j].mean()),'W2 col arm',W2[:7,j].round(2))
```