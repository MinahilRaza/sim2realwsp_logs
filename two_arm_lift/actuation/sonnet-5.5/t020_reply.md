HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). Because the policy often saturates robot0's commands (pre-clip |z| > 2), the arm cruises at nearly twice the trained top speed, about 0.30 vs 0.16 rad/s per saturated joint. Scaling outputs or inputs cannot slow it, because the final clip hides the change.

The comparison was informative but negative. Output scaling alone (Fix C) barely changed peak speed (0.59 → 0.49 even at s = 0.55). It reduced robot0's path deviation only modestly at step 10 (31 → 21 mm), and the deviation at step 24 was unchanged. Inflating the velocity reading (Fix B) made things worse at every strength (deviation at step 24 rose to 95–106 mm). So the network's velocity pathway is not a simple brake, and more perceived velocity pushes the arm further off course. I need to locate which robot0 joints carry the excess speed, and whether their commands are saturated at those moments. That decides where a correction can act at all. I'll compare per-joint peak speeds and the fraction of saturated pre-clip commands, for the reference and target-dynamics simulations over the first 25 steps. I'll also check which joints dominate the grip-site deviation, by swapping one joint's trajectory at a time into the reference FK.

```python
def preclip_batch(W,O):
    x,p0,h0,p1,h1,out=[np.asarray(z) for z in policy_forward(W,O.reshape(-1,119))]
    return (np.asarray(W['W2'])@h1.T+np.asarray(W['b2'])[:,None]).T.reshape(O.shape[0],O.shape[1],16)
Zr=preclip_batch(W0,REF_O); Zt=preclip_batch(W0,TGO)
print('peak |v| per joint ref   ', np.abs(REF_O[:,:,40:47]).max(1).mean(0).round(3))
print('peak |v| per joint target', np.abs(TGO[:,:,40:47]).max(1).mean(0).round(3))
print('frac |z|>1 ref   ', (np.abs(Zr[:,:,0:7])>1).mean((0,1)).round(2))
print('frac |z|>1 target', (np.abs(Zt[:,:,0:7])>1).mean((0,1)).round(2))
print('mean z ref joint1 by step', Zr[:,:,1].mean(0).round(2))
print('mean v ref joint1 by step', REF_O[:,:,41].mean(0).round(3))
print('mean v tgt joint1 by step', TGO[:,:,41].mean(0).round(3))
# which joints drive eef deviation at step 15: replace one joint's target trajectory with ref and compute FK deviation
qref=REF_O[:,15,19:26]; qtg=TGO[:,15,19:26]
pref,_=fk_pos_rot(0,qref)
for j in range(7):
    qq=qref.copy(); qq[:,j]=qtg[:,j]; p,_=fk_pos_rot(0,qq)
    print('joint',j,'alone -> eef dev mm', (np.linalg.norm(p-pref,axis=1).mean()*1000).round(1), ' mean dq', np.abs(qtg[:,j]-qref[:,j]).mean().round(3))
```