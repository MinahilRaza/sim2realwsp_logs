HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the hand arrives steeply tilted, are hit hardest.

The saved tensors implement the gate exactly. The first-layer unit's pre-activation equals 250 times the gate variable to numerical precision on all 60,000 recorded observations, and the second-layer unit matches its formula. No normalised input comes near the clip limit of 10, and the unit pair connects only to the gripper output (weight -10). The remaining uncertainty is dynamic, and one part of it can still be probed offline. The policy starts its clamp-and-lift when the joint velocities drop, and the open-handed descent under the gate is slower than the recorded dives. If a modest slowdown already flipped the arm into lifting, the gated hand could abort before reaching the release height. I will scan the velocity readings from full recorded speed down to zero on open-fingered dive states at several heights and see where the commanded vertical motion changes sign and what the gripper command does there, for the original and the edited weights.

```python
def vel_scan(Xbase, W, h_t, label):
    line = '  %s h %.3f:'%(label, h_t)
    for vs in (1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.0):
        ff, zz, ge, ce, er = field_at(Xbase, W, h_t, 0.0, vs)
        # fraction of states with upward command
        sf, _, _, f = horiz_geom(Xbase); h0 = Xbase[:,51]-Xbase[:,9]
        dw = f*(sf - 0.0)[:,None]; dw[:,2] = h_t - h0
        Xd,_,_ = displace(Xbase, dw); Xd = open_fingers(Xd); Xd[:,35:42] *= vs; Xd[:,42:49] *= vs
        o = raw_out(W, Xd); cz = cart_cmd(Xd, o)[:,2]*1000
        line += ' v×%.1f: dz %+6.1f (up %.2f) grip %+5.2f |'%(vs, zz, (cz>0).mean(), ge)
    print(line)
print('speed of joints in the recorded dive base states: mean |joint_vel| %.3f rad/s'%np.abs(Xb[:,35:42]).mean())
for h_t in (0.07, 0.055, 0.045):
    vel_scan(Xb, Worig, h_t, 'TARGET orig  ')
    vel_scan(Xb, Wsv, h_t,   'TARGET edited')
vel_scan(Xb_tr, Worig, 0.075, 'TRAIN  orig  '); vel_scan(Xb_tr, Wsv, 0.075, 'TRAIN  edited')
```