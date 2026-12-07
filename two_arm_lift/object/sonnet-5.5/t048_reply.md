HYPOTHESIS: The policy never saw the handle height vary in training, so its descent toward the handle is effectively open-loop in z. Neither the observed handle height nor eef_pos z changes the early z command. In the target the 1.2x larger pot puts the bar 2.8 cm higher, so the arm descends onto the bar before it has moved outward and gets stuck there.

Run 47 showed eef_pos has exactly zero influence on the action. Moving the whole arm 2.8 cm higher, consistently, does not make the policy command more descent in the first 15 steps; it adds slightly upward motion. So there is no early height feedback to "re-aim". Before designing an anticipation-style edit, I need to check two things. First, whether height feedback appears later in the approach (steps 20-45, just before grasping). Second, why eef_pos is dead, which could be saturated normalisation or zero W0 columns.

If late-approach feedback exists, a perception shift could work by making the arm believe it is lower or the handle is lower. If there is none, the fix must change the descent command itself, scaled by a pot-size cue the network can read. The candidate cue is mean(handle z) - pot z: 6.0 cm in training versus 7.4 cm in target, linear in the inputs.

```python
mu = NM['obs_mean']; var = NM['obs_var']; eps = NM['epsilon']; clipv = NM['clip_obs']
sd = np.sqrt(var+eps)
for nm in ['pot_pos','handle0_xpos','handle1_xpos','gripper0_to_handle0','robot0_eef_pos','robot1_eef_pos','robot0_joint_pos']:
    s = OBS_FIELDS[nm]; print(nm, 'mu', np.round(mu[s],3), 'sd', np.round(sd[s],4), '|W0 col norm|', np.round(np.linalg.norm(load_original('W0')[:,s],axis=0),3))
print('clip', clipv)
# late-approach z feedback: training steps 20-45, only robot not yet grasping
for r,J in [(0,J0),(1,J1)]:
    m = ~tr['phases'][:,20:45,2+r]
    O2 = tr['obs'][:,20:45][m]
    base = cmd_vel(O2,W,r,J)
    for parts in [('q','eef','g'),('q',),('g',)]:
        o2,_ = perturb(O2,r,J,0.028,parts)
        dv = cmd_vel(o2,W,r,J)-base
        print(f'late robot{r} n={len(O2)} arm +2.8cm via {parts}: d cmd step {dv.mean(0).round(4)} base {base.mean(0).round(4)}')
```