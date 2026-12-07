HYPOTHESIS: the policy decides when to close mainly from its own arm velocity and acceleration profile (a time-keeper) rather than from the hand-cube geometry, so on episodes where the hand is still more than 2 cm above its grasp height at that moment it closes too early, producing a marginal high grasp that a heavier cube then pulls out of.

Bad outcomes are 54% when the hand is more than 2 cm too high at closing versus about 8% when it is within 1.2 cm, and the failing target episodes 16, 18 and 6 close at z_c = -26, -24 and -18 mm. The ablation earlier showed a7 in the grasp phase depends on joint_vel, joint_acc and cube_pos much more than on g2c (0.105). Before designing any edit I need to see exactly how raw a7 depends on geometry versus dynamics in the approach window. I'll examine raw (unclipped) a7 versus time-to-close, with counterfactual forward passes that vary only g2c z, eef z (hand lower) or the arm velocity inputs in that window.

```python
def raw_out(ob): return policy_forward(Wd, ob)[-1]
# window of states: t in [tc-12, tc+1] for all train eps
sel=[]; 
for e in range(100):
    tc = first_close(tr['actions'][e,:,7])
    for t in range(tc-12, tc+2): sel.append((e,t,t-tc))
sel=np.array(sel); ob=tr['obs'][sel[:,0],sel[:,1]]; rel=sel[:,2]
base=raw_out(ob)
print('raw a7 by time-to-close:', {int(r): round(float(base[rel==r,7].mean()),2) for r in range(-12,2,2)})
# counterfactual: shift g2c z only by +10mm / -10mm; shift eef_z channel; cube_pos z
def cf(mod):
    o2=ob.copy(); mod(o2); return raw_out(o2)
out_up = cf(lambda o: o.__setitem__((slice(None),9), o[:,9]+0.010))
out_dn = cf(lambda o: o.__setitem__((slice(None),9), o[:,9]-0.010))
print('d a7 / (+10mm g2c_z): mean %.3f   (-10mm): %.3f'%((out_up[:,7]-base[:,7]).mean(), (out_dn[:,7]-base[:,7]).mean()))
for r in [-10,-6,-3,-1]:
    m=rel==r; print(' rel',r,'a7 base %.2f, +10mm %.2f, -10mm %.2f'%(base[m,7].mean(), out_up[m,7].mean(), out_dn[m,7].mean()))
# velocity-group ablations in this window, to show what keys the closing
for g in ['joint_vel','joint_acc','gripper_qpos','eef_pos','gripper_to_cube_pos','cube_pos']:
    o2=ob.copy(); o2[:,OBS_FIELDS[g]]=obs_m[OBS_FIELDS[g]]; o=raw_out(o2)
    print('ablate %-20s a7 change: mean %.3f rms %.3f ; arm rms %.3f'%(g,(o[:,7]-base[:,7]).mean(), np.sqrt(((o[:,7]-base[:,7])**2).mean()), np.sqrt(((o[:,:7]-base[:,:7])**2).mean())))
# eef speed profile (z) before close
vz = np.array([tr['obs'][e,tc_-12:tc_+2,47] for e,tc_ in [(e, first_close(tr['actions'][e,:,7])) for e in range(100)]])
print('mean eef z drop per step in window (mm):', (np.diff(vz,axis=1).mean(0)*1000).round(2))
```