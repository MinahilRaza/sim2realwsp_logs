HYPOTHESIS: closing the gripper a few steps earlier than the hand-cube geometry allows is the dominant avoidable cause of marginal first grasps; delaying the close while the fingers are open and the hand is still high lifts the grasp quality (later closers have 6% bad outcomes vs 26% for early ones).

Bad rate falls monotonically with closing step (26%, 19%, 17%, 10%, 6%), and the hand's height relative to the cube settles only at about step tc + 9 (g2c z from -10 to -1 mm) so closing starts about 9 mm too soon on average. The network has no dedicated close units, and no tool short of a hand-built circuit can bring in a strong dependence on hand height. To choose the least invasive units to reuse, I'll measure each hidden unit's causal importance by mean-replacement ablation (actions rms change over a mixed sample of recorded states, all phases), for layer 0 and layer 1.

```python
rs=np.random.RandomState(1)
idx=rs.choice(len(O_all),6000,replace=False)
ob_s=O_all[idx]
x_s,pre0_s,h0_s,pre1_s,h1_s,out_s=policy_forward(Wd,ob_s)
base_s=np.clip(out_s,-1,1)
def eval_with(Wmod, ob):
    return np.clip(policy_forward(Wmod, ob)[-1],-1,1)
# layer-1 unit ablation (set its activation to mean): equivalent to zeroing W2 column and adding mean to bias
imp1=np.zeros(256); imp0=np.zeros(256)
for k in range(256):
    W2m=W2.copy(); b2m=b2.copy(); b2m=b2m+W2[:,k]*h1_s[:,k].mean(); W2m[:,k]=0
    W=dict(Wd); W['W2']=W2m; W['b2']=b2m
    o=eval_with(W, ob_s); imp1[k]=np.sqrt(((o-base_s)**2).mean())
print('h1 ablation rms action change: quantiles', np.percentile(imp1,[0,5,25,50,75,100]).round(4))
print('least impactful h1:', np.argsort(imp1)[:10], np.sort(imp1)[:10].round(4))
# layer-0 unit ablation: replace its contribution to pre1 by mean contribution
for k in range(256):
    b1m=b1+W1[:,k]*h0_s[:,k].mean(); W1m=W1.copy(); W1m[:,k]=0
    W=dict(Wd); W['W1']=W1m; W['b1']=b1m
    o=eval_with(W, ob_s); imp0[k]=np.sqrt(((o-base_s)**2).mean())
print('h0 ablation rms action change: quantiles', np.percentile(imp0,[0,5,25,50,75,100]).round(4))
print('least impactful h0:', np.argsort(imp0)[:10], np.sort(imp0)[:10].round(4))
# which h0 units have the lowest activation variance (nearly constant) among least impactful
print('h0 std for least impactful:', h0_s.std(0)[np.argsort(imp0)[:10]].round(3))
print('h1 std for least impactful:', h1_s.std(0)[np.argsort(imp1)[:10]].round(3))
```