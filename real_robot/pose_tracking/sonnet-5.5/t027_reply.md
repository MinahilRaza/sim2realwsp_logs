HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

On the late small oscillations the surrogate matches el1, wr0 and wr1 almost perfectly (amplitude ratio about 0.95, correlation 0.96-0.99, no lag). It over-responds by about 2-2.7 times on sh1 (and somewhat on sh0), and slightly under-responds on el0. The real shoulder joints evidently damp small fast commands, which the single shared fit misses and which could by itself make the surrogate loop unstable. I will fit each joint separately, with an added small-motion play (friction-like) term and an extra lag, and recheck the small-signal amplitude match.

```python
def arm_open(x, params, n=None, q0=None):
    # params per joint: arrays (dead, tau, Ds, play)
    dd, tt, ds, play = params
    n = len(x['q']) if n is None else min(n,len(x['q']))
    tm = x['loop_t'][:n]-x['loop_t'][0]
    st = x['sent_t'][:n]-x['loop_t'][0]
    new = np.r_[False, np.diff(st)!=0]
    j_n = len(dd)
    idx = params_idx
    q = x['q'][0][idx].copy(); v = x['qd'][0][idx].copy()
    seg_t=np.zeros(j_n); seg_q=q.copy(); seg_v=v.copy(); seg_p=x['sent'][0][idx].copy(); seg_D=0.2*ds
    h=0.002
    tg_ = np.arange(0, tm[-1]+h, h)
    # command activation schedule per joint
    cmds = [(st[k], x['sent'][k][idx]) for k in np.where(new)[0]]
    act_t = np.array([c[0] for c in cmds])[:,None] + dd[None,:]
    P = np.array([c[1] for c in cmds])
    ptr = np.zeros(j_n,int)
    out=np.zeros((len(tg_),j_n)); q_f = q.copy(); lag = q.copy(); m = q.copy()
    al = 1-np.exp(-h/np.maximum(tt,1e-4))
    for s,t in enumerate(tg_):
        out[s]=m
        for j in range(j_n):
            while ptr[j] < len(cmds) and act_t[ptr[j],j] <= t:
                r,rvv=cubic(seg_q[j],seg_v[j],seg_p[j],seg_D[j],t-seg_t[j]); seg_t[j],seg_q[j],seg_v[j],seg_p[j]=t,r,rvv,P[ptr[j],j]; ptr[j]+=1
        r,_ = cubic(seg_q,seg_v,seg_p,seg_D,t+h-seg_t)
        lag = lag + al*(r-lag)
        m = np.clip(m, lag-play, lag+play)
    pos = np.stack([np.interp(tm, tg_, out[:,j]) for j in range(j_n)],1)
    vel = np.stack([np.interp(tm, tg_, np.gradient(out[:,j], h)) for j in range(j_n)],1)
    return pos, vel
def res_j(p, j, sel, nmax=300):
    global params_idx
    params_idx=[j]
    d,tau,ds,play = p
    r=[]
    for i in sel:
        x=tlogs[i]
        pos,vel = arm_open(x, (np.array([d]),np.array([tau]),np.array([ds]),np.array([play])), n=nmax)
        e = (vel[:,0]-x['qd'][:len(vel),j])[10:]
        r.append(e)
    return np.concatenate(r)
perjoint=[]
for j in range(6):
    s = least_squares(res_j, x0=[0.018,0.015,1.0,0.001], args=(j,[1,2,9],260), bounds=([0.0,0.001,0.6,0.0],[0.1,0.2,2.0,0.02]), diff_step=0.05, max_nfev=40)
    perjoint.append(s.x)
    r = res_j(s.x, j, [5,6,13], 260); rb = res_j([REAL[0],REAL[1],REAL[2],0.0], j, [5,6,13], 260)
    ref = np.concatenate([tlogs[i]['qd'][10:260,j] for i in [5,6,13]])
    print(J[j], 'dead %.4f tau %.4f Ds %.3f play %.4f'%tuple(s.x), 'val R2', np.round(1-np.sum(r**2)/np.sum(ref**2),3), 'shared model R2', np.round(1-np.sum(rb**2)/np.sum(ref**2),3))
```