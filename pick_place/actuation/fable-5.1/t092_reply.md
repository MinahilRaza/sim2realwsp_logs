HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay), so the arm runs at ~0.72× speed; the policy reads joint velocity as a progress/phase cue, so in the target it mis-times the grasp (fingers pre-close too early and too far, toppling or missing the carton) and the carry/release geometry drifts toward larger x, making the already marginal placement fail.

The release table shows a second, smaller effect: in the target the carton x at release is systematically larger (median ≈ 0.10 vs training 0.082; 6 of 12 releases at x > 0.10, the compartment edge), which produced the two placement failures (ep13 x = 0.168, ep19 x = 0.104 → final 0.162), while the hand–carton offsets and heights at release are normal; the velocity rescale does not change carry/release actions in the matched-neighbour test (joint error 0.366→0.380, gripper agreement unchanged), so it neither fixes nor harms this. I will now trace the carry paths (carton x,y from lift to release) in target vs matched training episodes, the hand yaw at release, and the per-joint motion during the carry, to find why the hand ends up 2–3 cm further in +x: a yaw-triggered release in a distorted (unevenly slowed) arm path, or the 2-step delay acting on a motion with a +x component. If the release yaw is the same in both environments but the joints that set the radius lag behind, the fix would be in how the release trigger reads the arm state; if the delay explains it, nothing in the weights can anticipate it except an earlier release trigger.

```python
def yaw_site(o):
    q = o[..., 56:60]; x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
print('ep | env | lift t (mx,my) | carry t (mx,my) | release t (mx,my) | yaw@release | eef vel dir xy at release (cm/step) | joints q at release (0..6)')
for e in [0,3,4,6,7,8,12,13,17,19]:
    for name,D,A,Rt in [('tg',tg,a_tg_o,dtg),('tr',tr,a_tr_o,dtr)]:
        fs = D['phase_first_step'][e]; o = D['obs'][e]
        r = Rt[Rt.ep==e]
        if len(r)==0 or fs[2]<0: print(f'{e:2d} | {name} | no release'); continue
        t = int(r.t.iloc[0]); tl=fs[2]; tc=fs[3] if fs[3]>=0 else t
        v = (o[t,49:51]-o[t-2,49:51])/2*100
        print(f'{e:2d} | {name} | {tl:3d} ({o[tl,7]:+.3f},{o[tl,8]:+.3f}) | {tc:3d} ({o[tc,7]:+.3f},{o[tc,8]:+.3f}) | {t:3d} ({o[t,7]:+.3f},{o[t,8]:+.3f}) | {np.degrees(yaw_site(o[t])):+6.1f} | ({v[0]:+.2f},{v[1]:+.2f}) | {np.round(o[t,14:21],2)}')
print('\nTRAIN release yaw pct10/50/90:', np.percentile([np.degrees(yaw_site(tr['obs'][int(e),int(t)])) for e,t in zip(dtr.ep,dtr.t)],[10,50,90]).round(1))
print('TARGET release yaw:', np.round([np.degrees(yaw_site(tg['obs'][int(e),int(t)])) for e,t in zip(dtg.ep,dtg.t)],1))
```