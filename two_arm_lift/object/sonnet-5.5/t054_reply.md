HYPOTHESIS: The 1.2x larger target pot raises the handle bar and rim by 2.8 cm and moves the bar 1.4 cm outward. The policy brings its gripper to a fixed absolute height of about 0.93 m in both environments (bar-relative minimum about 0 in training vs -2 to -3 cm in target), so in the target it drives into the higher bar or rim instead of stopping above it.

Run 53 refuted the idea that this fixed height is read from the perceived arm configuration. Shifting perceived joints, eef and handles by 2.8 cm barely changed the modelled target descent: bar-relative minimum -2.0 → -1.7 cm for robot0 and -3.4 → -2.5 cm for robot1. Yet the modelled minimum absolute height stays near 0.93 m in both environments. So the descent must be governed by other inputs, such as joint velocity or acceleration, which give momentum-like open-loop dynamics, or by the xy offsets to the handle.

Next I'll run a finite-difference importance analysis on training approach states (steps 0-35, not yet grasping). For each input group, I'll measure how much the commanded vertical and radial grip-site motion changes per one standard deviation of that input. That tells me which pathway sets the descent depth and timing. If one or two groups dominate the vertical command, the fix should act there. If no observed quantity regulates height, I'll need an anticipation-type edit that adds the missing height feedback through existing hidden units.

```python
groups = {}
for nm,s in OBS_FIELDS.items(): groups[nm]=s
Oa = tr['obs'][:, 0:35].reshape(-1,119)
mask = ~(tr['phases'][:,0:35,2] | tr['phases'][:,0:35,3]).reshape(-1)
Oa = Oa[mask][::3]
sd_data = Oa.std(0)+1e-9
W = current_weights()
def cmd_world(obs, W):
    a = policy_act(W, obs)
    return (0.05*a[:,0:7])@J0, (0.05*a[:,8:15])@J1
b0c, b1c = cmd_world(Oa, W)
imp = []
for nm,s in groups.items():
    o2 = Oa.copy()
    # perturb each column of the group by +1 data-sd (one at a time), sum squared responses
    d0z=0; d0y=0; d1z=0; d1y=0
    for c in range(s.start, s.stop):
        o3 = Oa.copy(); o3[:,c] += sd_data[c]
        c0,c1 = cmd_world(o3,W)
        d0z += np.mean(np.abs(c0[:,2]-b0c[:,2])); d0y += np.mean(np.abs(c0[:,1]-b0c[:,1]))
        d1z += np.mean(np.abs(c1[:,2]-b1c[:,2])); d1y += np.mean(np.abs(c1[:,1]-b1c[:,1]))
    imp.append((nm, d0z, d0y, d1z, d1y))
I = pd.DataFrame(imp, columns=['group','r0_z','r0_y','r1_z','r1_y']).set_index('group')
print('baseline |cmd| r0 z %.4f y %.4f ; r1 z %.4f y %.4f' % (np.abs(b0c[:,2]).mean(), np.abs(b0c[:,1]).mean(), np.abs(b1c[:,2]).mean(), np.abs(b1c[:,1]).mean()))
print((I*1000).round(2).sort_values('r0_z',ascending=False).to_string())
```