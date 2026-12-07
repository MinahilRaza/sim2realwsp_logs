HYPOTHESIS: The target gripper's command ramp is about 3x slower. Closing fingers then look "already stopped", so the policy lifts too early and misses the grasp. Opening has about 20 steps of dead time instead of 7, which moves the drop point about 7 cm along the carry path. In seeds 4 and 17, a disturbed lift also leaves the arm still rising over the compartment, and the policy delays the open command.

Run 42 shows the late release in seeds 4 and 17 is set almost entirely by joint_vel. Swapping in the training joint velocities flips a7 from +1.4 to +2.5 down to about -0.2 to -0.9. No other group matters: gripper width, gripper velocity, milk/eef positions and m2e all leave a7 above +0.4. In these two target episodes the carton is still rising during carry (milk z 0.99 → 1.02). At the matched training state it is descending (0.96).

So the policy seems to trigger release on "arm descending/decelerating" joint velocities, and the delay looks secondary: the arm motion in 4/17 is out of phase. Now I will check that interpretation. I will compute eef velocity at release onset in all training episodes and in the target episodes, then swap single joint_vel components to see which joints carry the trigger. If release onset in training consistently has dz<0 while target 4/17 has dz>0, the late release is a downstream effect of the disturbed grasp/lift rather than a separate pathway. That would argue against a release-specific edit for these seeds.

```python
def eefvel(obs): 
    v = np.zeros_like(obs[:,49:52]); v[1:] = obs[1:,49:52]-obs[:-1,49:52]; return v
print('TRAIN release onset eef vel (mm/step), milk z')
vs=[]
for s in range(100):
    r = release_info(tr, s)
    if r is None or r[1] is None: continue
    t = r[1]; v = eefvel(tr['obs'][s])[t]*1000; vs.append(v)
vs=np.array(vs); print('n',len(vs),'mean',np.round(vs.mean(0),1),'sd',np.round(vs.std(0),1),'frac dz<0',np.mean(vs[:,2]<0))
print('TARGET release onset')
for e,s in enumerate(seeds_tg):
    r = release_info(tg,e)
    if r is None or r[1] is None: continue
    t=r[1]; print(s, t, np.round(eefvel(tg['obs'][e])[t]*1000,1))
# target 4/17: eef vel trajectory during late carry
for s, ts in [(4,range(196,230,3)),(17,range(178,206,3))]:
    e = int(np.where(seeds_tg==s)[0][0]); v = eefvel(tg['obs'][e])*1000
    print('tg',s,[(t, np.round(v[t],1).tolist(), round(float(tg['actions'][e,t,7]),2)) for t in ts])
# single-joint joint_vel swap at seed 4 t=210, seed 17 t=195
for s,ttg,ttr in [(4,210,176),(17,195,165)]:
    e = int(np.where(seeds_tg==s)[0][0]); o_tg=tg['obs'][e,ttg]; o_tr=tr['obs'][s,ttr]
    res=[]
    for j in range(7):
        o=o_tg.copy(); o[35+j]=o_tr[35+j]; res.append(round(float(acts(Wo,o[None])[0,7]),2))
    print(s,'single jv swap',res,'tg jv',np.round(o_tg[35:42],2),'tr jv',np.round(o_tr[35:42],2))
```