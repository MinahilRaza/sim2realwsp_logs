HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers have clamped handle0, the handle ends up gripped in the wrong place (or missed), and the marginal hold later slips and is released.

Seed 56 fits this chain: robot0 starts rising at step 37 with its command at +0.1 (gap 44 mm), the fingers land on the handle while the hand is moving, the hold has a smaller finger gap than in training (21.3 vs 24.7 mm) and loses two-pad contact at step ~136; the pot then creeps in robot1's grip (gap1 26→41 mm over 250 steps) until robot1 lets go at step ~290. So the late drops are downstream of the bad initial grasp, not a separate effect. To test the gate cleanly without the arm's self-reinforcing motion, I will build synthetic "arm waits, fingers close slowly" sequences: freeze each target episode's observation at the moment the hand has arrived (lowest hand height before the close command saturates) and replace only the finger position/velocity inputs by my validated finger model closing at the target rate (0.1/step) onto a 24 mm handle. If the original network turns the lift on while the simulated fingers are still moving, and a ×2 velocity reading keeps it waiting until they stop, the edit's mechanism is confirmed in the regime that matters for closed loop.

```python
def sim_close(p0, c0, speed, nsteps, stop=0.012):
    p,v,c = sim_finger(np.ones(nsteps), p0, speed=speed, c0=c0, lo=stop)
    return p[1:], v[1:], c
def synth_seq(base_obs, speed, nsteps=26, stop=0.012, c_start=None, p_start=None):
    p0 = base_obs[65] if p_start is None else p_start
    p,v,c = sim_close(p0, c_start, speed, nsteps, stop)
    O=np.repeat(base_obs[None],nsteps,0).copy()
    O[:,65]=p; O[:,66]=-p; O[:,67]=v; O[:,68]=-v
    return O,c,p,v
def with_scale(O,s):
    O2=O.copy(); O2[:,67:69]*=s; return O2
rowsL={1:[],2:[],3:[]}; cs=[]; vs=[]; used=[]
for e in range(20):
    f0=full0_tg[e]
    if f0<=0 or f0>150: continue
    lo=max(f0-20,0); tb=lo+int(np.argmin(obs_tg[e,lo:f0+1,56]))
    cstart=c0_tg[e,tb-1] if tb>0 else 0.0
    O,c,p,v = synth_seq(obs_tg[e,tb], 0.1, c_start=cstart)
    used.append((seeds[e],tb,round(float(cstart),1)))
    cs.append(c); vs.append(v)
    for s in (1,2,3):
        rowsL[s].append(lift_from_out(raw_out(W,with_scale(O,s)))[0])
print(used)
# align on the step when simulated fingers stop (|v|<2mm/s first time after moving)
def stop_step(v): 
    mv=np.abs(v)>0.01
    i=np.argmax(mv); j=i+np.argmax(np.abs(v[i:])<0.003); return j
al={s:[] for s in rowsL}; alv=[]
for k in range(len(vs)):
    j=stop_step(vs[k])
    if j-12>=0 and j+6<=26:
        alv.append(vs[k][j-12:j+6]*1000)
        for s in rowsL: al[s].append(rowsL[s][k][j-12:j+6])
print('n',len(alv),'offset from finger stop: -12..+5')
print('sim qvel', np.mean(alv,0).round(0))
for s in rowsL: print(f'lift0 x{s}', np.mean(al[s],0).round(1), ' frac>0:', (np.array(al[s])>0).mean(0).round(2))
```