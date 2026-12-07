HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's descent is feed-forward and independent of horizontal alignment, so in the target the fingertips reach the loop/wall/bar height while still 4–9 cm inboard of the bar and the arm stalls pushing down.

No layer-0 unit is unused (every unit has influence ≥0.66 on layer 1), and the world-frame y component is a poor proxy for the handle-frame "out" distance (corr 0.3–0.55, yaw spans 120–238°), so a hover gate must use a box test |rel_x|<t and |rel_y|<t (4 threshold units per arm) plus an "eef above the bar" unit (rel_up < −1 cm) so it is off during grasp/lift/hold, relayed by one layer-1 unit per arm to a joint-space +z direction. This is a gated-controller edit (fallback kind), justified because the needed dependence does not exist anywhere in the network; to keep the footprint minimal I first measure, for every hidden unit, how much the policy's actions change over all recorded states when that unit is removed (outgoing weights zeroed, bias compensated by its mean activation), and pick the 10 layer-0 and 2 layer-1 units with the smallest effect. I expect to find units whose removal changes actions by <0.02 on average.

```python
W=current_weights()
Oeval=np.concatenate([o_tr[:, ::5].reshape(-1,119), o_tg[:, ::2].reshape(-1,119)])   # 10000+5000 states
x,pre0,h0,pre1,h1,out=policy_forward(W,Oeval)
a_base=np.clip(out,-1,1)
m0=h0.mean(0); m1=h1.mean(0)
cost0=np.zeros(256); cost0max=np.zeros(256)
for u in range(256):
    pre1_new = pre1 - np.outer(h0[:,u]-m0[u], W['W1'][:,u])
    h1n=np.tanh(pre1_new); a_new=np.clip(h1n@W['W2'].T+W['b2'],-1,1)
    d=np.abs(a_new-a_base); cost0[u]=d.mean(); cost0max[u]=d.mean(1).max()
cost1=np.zeros(256); cost1max=np.zeros(256)
for u in range(256):
    a_new=np.clip(out - np.outer(h1[:,u]-m1[u], W['W2'][:,u]),-1,1); d=np.abs(a_new-a_base); cost1[u]=d.mean(); cost1max[u]=d.mean(1).max()
c0=np.argsort(cost0)[:14]; c1=np.argsort(cost1)[:6]
print('cheapest layer-0 units (u, mean|da|, max-state mean|da|):', [(int(u),round(float(cost0[u]),4),round(float(cost0max[u]),3)) for u in c0])
print('cheapest layer-1 units:', [(int(u),round(float(cost1[u]),4),round(float(cost1max[u]),3)) for u in c1])
print('median cost0 %.4f, median cost1 %.4f'%(np.median(cost0),np.median(cost1)))
np.save('/work/cost0.npy',cost0); np.save('/work/cost1.npy',cost1)
```