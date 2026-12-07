HYPOTHESIS: the policy reads the arm's joint-velocity profile as its phase clock for the gripper; the target arm (2-step delay, ~0.72× speed from lower stiffness) never reaches the training descent speed, so the policy misreads the slow descent as "arrival" and closes too high, and the lagging approach also leaves 2–3 cm lateral error, so grasps that do occur slip.

The counterfactual supports the velocity-reading repair: multiplying the joint_vel input columns by 1.39 reduces the target's P(close) at d_z 0.10–0.20 m from 0.50–0.57 to 0.26–0.0 (training: 0.28–0.16) while keeping closing probable near the carton, and changes training-state joint actions by only 0.09 on average; rescaling acceleration columns ×2 instead made premature closing worse, so the acceleration channel should not be amplified. Before deciding on the edit, I want to understand the post-grasp failures (ep 1, 5, 9, 10, 13: grasp but no lift/carry), since a fix that only times the close better will not help if the lift also fails for a different reason. I will print compact timelines around the grasp for these episodes (finger opening, d_xy, d_z, carton tilt, lift command), looking for slip (fingers closing past the carton width) versus a too-weak lift command.

```python
def timeline2(o,a,ph,e,t0,t1,step=4):
    print(' t   d_xy  d_z   eefz  milkz  a7   fing  grasp  tilt  |a1 a3 a5 (lift joints)')
    for t in range(t0,min(t1,500),step):
        dxy=np.linalg.norm(o[e,t,ep_pos][:2]-o[e,t,mp][:2]); dz=o[e,t,ep_pos][2]-o[e,t,mp][2]
        x,y,z,w=o[e,t,mq]; upz=1-2*(x*x+y*y)
        print(f'{t:3d} {dxy:6.3f} {dz:6.3f} {o[e,t,ep_pos][2]:6.3f} {o[e,t,mp][2]:6.3f} {a[e,t,7]:+5.2f} {o[e,t,gq][0]:6.4f} {int(ph[e,t,1])} {np.degrees(np.arccos(np.clip(upz,-1,1))):6.1f}  {a[e,t,1]:+.1f} {a[e,t,3]:+.1f} {a[e,t,5]:+.1f}')
for e,t0 in [(10,160),(13,130),(1,230)]:
    print('=== TARGET ep',e, 'phase onsets', tg['phase_first_step'][e]); timeline2(tg['obs'],tg['actions'],tg['phases'],e,t0,t0+60,4)
# fingers at grasp onset: train vs target (finger opening when grasp first holds) and d_xy
print('train: fing at grasp onset (median, 10-90%)', np.round(np.percentile([tr['obs'][e,tr['phase_first_step'][e,1],gq][0] for e in range(100) if tr['phase_first_step'][e,1]>0],[50,10,90]),4))
print('target: fing at grasp onset', np.round([tg['obs'][e,tg['phase_first_step'][e,1],gq][0] for e in range(20) if tg['phase_first_step'][e,1]>0],4))
print('target: d_xy at grasp onset', np.round([np.linalg.norm(tg['obs'][e,tg['phase_first_step'][e,1],ep_pos][:2]-tg['obs'][e,tg['phase_first_step'][e,1],mp][:2]) for e in range(20) if tg['phase_first_step'][e,1]>0],3))
print('train: d_xy at grasp onset median', np.round(np.median([np.linalg.norm(tr['obs'][e,tr['phase_first_step'][e,1],ep_pos][:2]-tr['obs'][e,tr['phase_first_step'][e,1],mp][:2]) for e in range(100) if tr['phase_first_step'][e,1]>0]),3))
```