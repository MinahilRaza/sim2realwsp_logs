HYPOTHESIS: The target pot is about 20% larger and heavier, with handles 2.8 cm higher and 1.4 cm further out. Starting lower and further inward relative to the bar, the policy's approach lands the open fingers on the rim or bar loop about 5 cm inside the bar, then presses down while trying to move laterally. The heavy pot does not slide, so friction keeps the gripper parked. The policy has no learned way to clear a rim in that position.

At the stalled target states, the stored gate (low, over the pot, open) turns robot0's command from 25 mm down to 3 mm up while keeping 22 mm outward. That is the intended unload-and-slide-out. For robot1 it lifts strongly (+26 mm) but moves sideways rather than outward. The gate fires in about 10% of training approach steps (more in failed episodes) and rarely during holds, so its effect in training should be limited. I'll build the gate from repurposed units, a fallback override because the network has no circuit that encodes rim clearance. To place its thresholds physically, I first measure the pot geometry from the data: handle height above the pot centre, handle radius, and the pot centre height in each environment. If the pot centre height tracks pot size, I can make the "over the pot" radius follow the observed pot height. In the same run I'll scan for near-constant hidden units in both layers that can be repurposed at negligible cost.

```python
# geometry from recorded first steps
for nm_, Oarr in [('TRAIN', Otr), ('TARGET', Otg)]:
    O0_ = Oarr[:, 0]
    pz = O0_[:, 2]; 
    for r in (0,1):
        h = O0_[:, sl('handle%d_xpos'%r)]
        print(f"{nm_} r{r}: pot_z {np.median(pz):.4f}  handle_z - pot_z {np.median(h[:,2]-pz):.4f}  |h-p|_xy {np.median(np.linalg.norm((h-O0_[:,:3])[:,:2],axis=1)):.4f} (sd {np.std(np.linalg.norm((h-O0_[:,:3])[:,:2],axis=1)):.4f})  start rh {np.median(np.linalg.norm((O0_[:,cs[r][3]]-O0_[:,:3])[:,:2],axis=1)):.4f}")
    print(f"   gripper qpos open (t=20) r0 {np.round(np.median(Oarr[:,20,sl('robot0_gripper_qpos')],0),4)}")
# free unit scan over all recorded observations
Ocat = np.concatenate([Otr.reshape(-1,119), Otg.reshape(-1,119)])
x_, pre0_, h0_, pre1_, h1_, out_ = policy_forward(Wo, Ocat)
h0_ = np.asarray(h0_); h1_ = np.asarray(h1_)
W1o = Wo['W1']; W2o = Wo['W2']
sd0_ = h0_.std(0); sd1_ = h1_.std(0)
# downstream effect if replaced by its mean: rms change of layer-1 preacts / outputs
eff0 = np.array([np.sqrt(np.mean(((h0_[:,u]-h0_[:,u].mean())[:,None]*W1o[:,u][None,:])**2, 0)).max() for u in range(256)])
eff1 = np.array([np.sqrt(np.mean(((h1_[:,u]-h1_[:,u].mean())[:,None]*W2o[:,u][None,:])**2, 0)).max() for u in range(256)])
o0_ = np.argsort(eff0); o1_ = np.argsort(eff1)
print('layer0 lowest-effect units:', [(int(u), round(float(eff0[u]),4), round(float(sd0_[u]),3), round(float(h0_[:,u].mean()),2)) for u in o0_[:24]])
print('layer1 lowest-effect units:', [(int(u), round(float(eff1[u]),4), round(float(sd1_[u]),3), round(float(h1_[:,u].mean()),2)) for u in o1_[:10]])
print('typical layer1 preact sd', np.median(np.asarray(pre1_).std(0)).round(3), ' typical out preact sd', np.median(np.asarray(out_).std(0)).round(3))
```