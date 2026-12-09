HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

Training uses a 2-step delay line, the same reference generator (integrated at 500 Hz), the same hold gate and the same observation terms, with stiff PD joints. So the two loops differ only downstream of the policy: 40 ms delay plus reference plus stiff joints in training, against the 10 Hz lookahead trajectory commands on the robot. Next I will fit a second-order joint response to the training data (reference to measured position), so that both loops are data-based. After that I can check that a surrogate of each loop reproduces its recorded behaviour before trusting it for edits.

```python
def pd_replay(ref, q0, v0, wn, z, h=0.002, dt=0.02):
    # ref: [T,6] reference at end of each step; ref interpolated linearly inside the step
    n = len(ref); q=q0.copy(); v=v0.copy(); out=[q.copy()]; outv=[v.copy()]
    ns=10
    for k in range(1,n):
        for s in range(ns):
            r = ref[k-1] + (ref[k]-ref[k-1])*(s/ns)
            v = v + h*(wn**2*(r-q) - 2*z*wn*v)
            q = q + h*v
        out.append(q.copy()); outv.append(v.copy())
    return np.array(out), np.array(outv)
def res_pd(p, j, sel):
    wn, z = p; r=[]
    for i in sel:
        x = trl[i]
        o,ov = pd_replay(x['ref'][:150,j:j+1], x['q'][0,j:j+1].astype(float), x['qd'][0,j:j+1].astype(float), wn, z)
        r.append((ov[:,0]-x['qd'][:150,j])[2:])
    return np.concatenate(r)
pdfit=[]
for j in range(6):
    sol = least_squares(res_pd, x0=[80.,0.8], args=(j,[0,1,2,3,10,20]), bounds=([10,0.05],[250,3.0]))
    pdfit.append(sol.x)
    r = res_pd(sol.x, j, [4,5,6,7,30,40,50])
    ref = np.concatenate([trl[i]['qd'][2:150,j] for i in [4,5,6,7,30,40,50]])
    print(J[j], np.round(sol.x,3), 'val vel R2', np.round(1-np.sum(r**2)/np.sum(ref**2),3))
```