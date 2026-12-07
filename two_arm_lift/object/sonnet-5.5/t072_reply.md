HYPOTHESIS: The 1.2x larger target pot puts the handle bar 2.8 cm higher and 1.4 cm farther out. The policy runs a coordinated feedforward reach (outward and down together), calibrated for about 8 cm of drop and 7 cm of outward travel. In the target only about 5 cm of drop is available for about 8 cm of outward travel, so the fingers reach bar height still inward and land on the bar or rim.

Run 71 showed why the upward drive alone helps little: it slows the outward motion as much as the descent. With the drive, robot0 is at -5.4 cm radially at step 20, against -3.9 cm without it and -3.3 cm in training. Perceiving a training-like vertical distance through gripper_to_handle z changes nothing.

So the target needs a flatter approach: less descent and the same or more outward progress. I'll test adding an outward component to the size-gated drive, pulling each gripper back toward its own robot (world -y for robot0, +y for robot1). That is approximately radial for pot rotations within ±60°; lateral feedback can absorb the off-axis part.

In the model I'll scan outward strength (0.2, 0.4, 0.6), together with the calibrated upward drive at full and 0.75x strength. I'll report radial and vertical progress, crossing step and offset, stuck probability and hover rate. A training-like crossing (about step 22-25, radial -2 to -3 cm) would support this two-component drive.

```python
Jy = {r: np.linalg.pinv(jac6(QG[r],r)) @ np.array([0,1.0,0,0,0,0]) for r in (0,1)}   # joint dir for +y world
def run_paths2(D, eps, amps_z=(0,0), amp_out=0.0, T=41, qshift=0.0):
    tf = (lambda o: perceive_parts(o, qshift, ('q','eef'))) if qshift else (lambda o:o)
    pa = policy_act
    nz = {r: np.abs(Jz[r]).max() for r in (0,1)}; ny = {r: np.abs(Jy[r]).max() for r in (0,1)}
    def pa2(W_, obs_):
        a = pa(W_, tf(obs_)).copy()
        a[...,0:7]  = np.clip(a[...,0:7]  + amps_z[0]*Jz[0]/nz[0] - amp_out*Jy[0]/ny[0], -1, 1)   # robot0 outward = -y
        a[...,8:15] = np.clip(a[...,8:15] + amps_z[1]*Jz[1]/nz[1] + amp_out*Jy[1]/ny[1], -1, 1)   # robot1 outward = +y
        return a
    globals()['policy_act'] = pa2
    try:
        P = {0:[],1:[]}
        for ep in eps:
            trj,_ = model_rollout(Wc, D, ep, T=T); d0,d1 = handle_frame_path(trj); P[0].append(d0); P[1].append(d1)
    finally: globals()['policy_act'] = pa
    return {r: np.array(P[r]) for r in (0,1)}
def cross_stats(P):
    s=[]
    for r in (0,1):
        rads=[]; ts=[]; ps=[]; hov=0
        for p in P[r]:
            idx = np.where(p[:,2]<0.03)[0]
            if len(idx)==0: hov+=1; continue
            rads.append(p[idx[0],1]); ts.append(idx[0]); ps.append(p_stuck_binned(p[idx[0],1]))
        s.append(f'r{r} t@x {np.mean(ts):4.1f} rad@x {np.mean(rads):+.3f} Pst {np.mean(ps):.2f} hov {hov/len(P[r]):.2f} | rad20 {P[r][:,20,1].mean():+.3f} z20 {P[r][:,20,2].mean():+.3f} rad40 {P[r][:,40,1].mean():+.3f} z40 {P[r][:,40,2].mean():+.3f}')
    return ' || '.join(s)
print('TRAIN orig            ', cross_stats(run_paths2(tr, range(20), T=61)))
for fz,ao in [(0,0.2),(0,0.4),(1.0,0.2),(1.0,0.4),(1.0,0.6),(0.75,0.4),(0.75,0.6)]:
    P = run_paths2(tg, range(20), (0.42*fz, 0.60*fz), ao, T=61)
    print(f'TARGET z{fz:.2f} out{ao:.1f}   ', cross_stats(P))
```