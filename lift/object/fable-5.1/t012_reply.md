HYPOTHESIS: the target cube is ~20% larger; (1) the wider finger spacing while holding is read by the network as "not yet grasped", suppressing its lift command so the heavier cube is held ~1.3 cm lower and sags below 0.84 m (eps 10, 15; marginal 1, 3); (2) the policy's descent carries a ~1 cm lateral error along the finger axis, which the 8 cm opening no longer tolerates for a 4.9 cm rotated cube, so a finger lands on top (eps 2, 6, 16, 18; ep 2 never recovers).

The sweep shows a monotone effect: the more the fingers are perceived as closed, the stronger the lift command (target hover states: vz 0.00009 at fully open → 0.00077 at the training hold width 4.1 cm → 0.00105 fully closed), and the target hold widths (4.9-7 cm) sit well below the training value — this is the mechanism for the lower hover; the hold actions in the target are ~5× larger than in training, more than the ~1.6× mass ratio, so the arm sagged until the suppressed command grew enough. Now I will characterise the lateral-offset mechanism in the approach phase across all 100 training episodes (distribution of the finger-axis offset at grasp onset, how the lateral tracking gain behaves in the descent), and test by counterfactual whether scaling the gripper_to_cube x/y inputs increases the lateral correction without disturbing the vertical descent command — that tells me whether a lateral-gain edit is a viable complement to the finger-spacing remap. If offsets > 0.6 cm are common at grasp onset, collisions with a 4.9 cm rotated cube will be frequent in the unseen target episodes and worth addressing.

```python
# distribution of finger-axis offset at grasp onset in training
print('train off_f at grasp onset: quantiles', np.quantile(dtr.off_f.dropna(), [0.1,0.25,0.5,0.75,0.9]).round(4))
print('fraction with off_f>0.6cm:', (dtr.off_f>0.006).mean(), ' >1cm:', (dtr.off_f>0.01).mean())
# how many train episodes would collide with a 2.45cm cube at their actual rel yaw? need = ext_2.45 + off_f > 0.04
ext245 = 0.0245*(np.cos(np.radians(dtr.rel_deg))+np.sin(np.radians(dtr.rel_deg)))
print('train eps predicted to collide if cube were 2.45cm:', ((ext245+dtr.off_f)>0.04).mean())
# lateral tracking: during descent (t in 40..75) regress lateral eef velocity proxy on g2c xy
def vxy(actions): return (actions[...,:7]*k) @ J[:2].T
seg_o = otr[:, 40:76, :].reshape(-1,60); seg_a = atr[:,40:76,:].reshape(-1,8)
v = vxy(seg_a); g = seg_o[:,7:9]
for ax,name in [(0,'x'),(1,'y')]:
    gain = (v[:,ax]*g[:,ax]).sum()/(g[:,ax]**2).sum()
    print('descent lateral gain %s: %.4f (m/step per m offset) ; mean|g2c %s|=%.4f' % (name, gain, name, np.abs(g[:,ax]).mean()))
# counterfactual: scale g2c x,y inputs on descent obs
for s in [1.0, 1.5, 2.0, 3.0]:
    O2 = seg_o.copy(); O2[:,7:9] *= s
    A2 = act(O2); v2 = vxy(A2); vz2 = vz(A2)
    gain_y = (v2[:,1]*g[:,1]).sum()/(g[:,1]**2).sum(); gain_x = (v2[:,0]*g[:,0]).sum()/(g[:,0]**2).sum()
    print('scale g2c xy x%.1f: lateral gain x=%.4f y=%.4f | mean vz=%.5f | mean a7=%+.3f | max|a|=%.2f' % (s, gain_x, gain_y, vz2.mean(), A2[:,7].mean(), np.abs(A2[:,:7]).mean()))
```