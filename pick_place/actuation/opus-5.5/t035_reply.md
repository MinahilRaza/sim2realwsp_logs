HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff. This causes (1) a misread "arrived" cue from the smaller joint velocities, which makes the gripper close early and oscillate during the approach, and (2) a slower carry along a lagging path, after which the policy releases the carton too early or in the wrong place, apparently because it times the release on cues calibrated to the stiff arm.

The drop in target episode 13 is not a grip failure but a premature release. The policy commands "open" at step 226-228 while the carton is at x ≈ 0.16-0.15 m, still outside the compartment (x ≤ 0.10), 16 cm high and moving at about 8.8 mm/step. The carton then falls onto the divider and bounces out to x ≈ 0.2. Candidate A gives practically the same release command (+0.24 vs +0.16, then -0.16), so velocity calibration alone does not fix the release. Episode 9 is different: the grasp at step 121 slipped as the fingers closed to 2-7 mm, a grip lost on a carton grasped off-centre, and there A holds the close command longer (+0.80 vs -0.23 at step 142). To see how the release decision depends on state, I'll compare, across all training and target episodes, the carton position, height and hand velocity at the first release command after lift. I'll also record where the carton lands and whether the episode succeeds. If training releases at a consistent position (e.g. already over the compartment or just before it with inward motion), while target releases happen earlier along the path or from higher up, the release timing needs its own explanation in terms of the servo change.

```python
def release_info(obs, act, ph, pf, succ, E):
    rows=[]
    for e in range(E):
        lt = pf[e,2]
        if lt < 0: continue
        # first step after lift onset where a7<0 for 2 consecutive steps
        a7 = act[e,:,7]; cand = [t for t in range(lt, 498) if a7[t]<0 and a7[t+1]<0]
        if not cand: continue
        t = cand[0]; m = obs[e,t,7:10]; v = (obs[e,t,49:52]-obs[e,t-3,49:52])/3*1000
        land = obs[e, min(t+25,499), 7:10]
        rows.append((e, t, m[0], m[1], m[2]-obs[e,0,9], v[0], v[1], v[2], land[0], land[1], succ[e]))
    return np.array(rows, float)
ri_tr = release_info(obs_tr, act_tr, ph_tr, tr['phase_first_step'], tr['success'], 100)
ri_tg = release_info(obs_tg, act_tg, ph_tg, tg['phase_first_step'], tg['success'], 20)
cols = ['ep','t','x','y','dz','vx','vy','vz','land_x','land_y','succ']
print('TRAIN release (median, 10%, 90%):')
for i,c in enumerate(cols[1:],1): print(f'  {c:7s}', np.percentile(ri_tr[:,i],[50,10,90]).round(3))
print('TARGET release rows:'); print(pd.DataFrame(ri_tg, columns=cols).round(3).to_string())
```