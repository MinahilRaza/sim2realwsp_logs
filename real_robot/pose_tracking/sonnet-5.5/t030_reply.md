HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, while joint friction lets small ripples die out only when the arm happens to settle (as on goal 0).

On the quiet goal-0 record the commands to el1 and wr0 wiggle by 0.015-0.04 rad peak to peak, yet the real el1 does not move at all (std 0.0001 rad) and wr0 barely does. The real joints therefore stick for small commands, which is why the friction-free surrogate over-rings there. I will fit a stick-and-slip variant of the arm model to both quiet and moving data, so that I can later test every edit against a pessimistic (no friction) and a realistic (friction) version of the real arm.

```python
def fric_open(i, j, W_s, k_lo, k_hi, v_th):
    # per-joint stick-slip on top of the fitted lag model; returns position and velocity at logged times
    global params_idx
    params_idx=[j]
    x=tlogs[i]
    dd,tt,ds,_ = PJ[j]
    pos,_v = arm_open(x, (np.array([dd]),np.array([tt]),np.array([ds]),np.array([0.0])))
    tm = x['loop_t']-x['loop_t'][0]
    tg_ = np.arange(0, tm[-1]+0.002, 0.002)
    lag = np.interp(tg_, tm, pos[:,0])
    return tm, tg_, lag
cache={}
def stick(lag, m0, ws, vth, h=0.002):
    m=m0; out=np.empty_like(lag); stuck=True
    prev=lag[0]
    for s,l in enumerate(lag):
        vl=(l-prev)/h; prev=l
        if stuck:
            if abs(l-m)>ws: stuck=False
        if not stuck:
            m = m + (l-m)*0.15
            if abs(vl)<vth and abs(l-m)<ws*0.5: stuck=True
        out[s]=m
    return out
def fric_res(i,j,ws,vth, sl=None):
    key=(i,j)
    if key not in cache: cache[key]=fric_open(i,j,0,0,0,0)
    tm,tg_,lag=cache[key]
    m=stick(lag, tlogs[i]['q'][0,j], ws, vth)
    vel=np.interp(tm,tg_,np.gradient(m,0.002)); pos=np.interp(tm,tg_,m)
    return vel, pos
sets = {'quiet(g0 late)':[(0,slice(250,900)),(4,slice(250,680))], 'moving':[(1,slice(10,250)),(5,slice(10,250)),(2,slice(10,250))], 'osc late':[(1,slice(250,400)),(5,slice(250,460)),(13,slice(200,380))]}
for j in range(6):
    if j==5: continue
    print(J[j])
    for ws in [0.0, 0.002, 0.004, 0.008, 0.012]:
        line=f"  ws {ws:.3f}"
        for name,lst in sets.items():
            num=0; den=0; a=0;b=0
            for i,sl in lst:
                vel,pos=fric_res(i,j,ws,0.02)
                rv_=tlogs[i]['qd'][sl,j]; num+=np.sum((vel[sl]-rv_)**2); den+=np.sum(rv_**2)
                a+=np.sum(vel[sl]**2); b+=np.sum(rv_**2)
            line+=f" | {name}: R2 {1-num/den:.2f} amp {np.sqrt(a/b):.2f}"
        print(line)
```