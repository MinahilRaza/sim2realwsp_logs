HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower. The policy times both its close command and its lift from its own arm motion (joint velocities and accelerations as the hand decelerates at the bottom of the descent), not from finger contact. In the target the fingers are still open when the self-timed lift starts.

The a7 field-swap shows the close decision at grasp is driven by joint_vel (+0.39 → +0.88) and joint_acc (→ +0.79). The gap input only provides negative feedback. Geometric fields (relative position, eef position) barely matter. Both the close and the lift come from the arm's own deceleration. Reading finger velocity more strongly only weakly brakes the lift (runs 11 and 18). Also, the 10 selected target failures are exactly the failures among seeds 0-22, and the three left-out seeds (16, 19, 20) must be successes. So the target success rate is roughly 13/23 ≈ 57% versus ~85% in training.

To design a network-level fix I need the hidden units that carry the lift. I'll compute each layer-1 unit's contribution to the vertical command proxy (z proxy through W2) at grasp onset+3 versus onset-6 in training. The top units by change are the lift mediators. Then I'll check which inputs drive them (W1 from h0, and h0 from inputs) and whether any already carry gripper-gap information that could be used to make the lift wait for finger contact.

```python
_,pre0,h0,pre1,h1,out = policy_forward(W, tr['obs'].reshape(-1,64))
h1=h1.reshape(100,500,256); h0r=h0.reshape(100,500,256)
zdir = zm.coef_ @ W['W2'][:7]   # per-unit contribution weight to z proxy (before clip)
pre_idx=[]; post_idx=[]
for k in range(100):
    g=grasp_on[k]
    if g<10 or g>480: continue
    pre_idx.append((k,g-6)); post_idx.append((k,g+3))
Hpre=np.array([h1[k,t] for k,t in pre_idx]); Hpost=np.array([h1[k,t] for k,t in post_idx])
dc = (Hpost-Hpre).mean(0)*zdir
order=np.argsort(-np.abs(dc))[:12]
print('top h1 units by change in z contribution (mm/step):')
for j in order:
    print(f'  unit {j:3d}: dcontrib {dc[j]*1000:+.3f}  zdir {zdir[j]*1000:+.3f}  h pre {Hpre[:,j].mean():+.2f} post {Hpost[:,j].mean():+.2f}  a7 weight {W["W2"][7,j]:+.2f}  a1 weight {W["W2"][1,j]:+.2f}')
print('total z contrib change', (dc.sum()*1000).round(3), 'top12 share', (dc[order].sum()/dc.sum()).round(2))
```