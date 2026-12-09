HYPOTHESIS: The real arm's extra lag (10 Hz commands executed as 0.2 s trajectories) turns the policy's strong velocity feedback (arm_qd and tip_vel inputs) from damping into excitation, producing the 4.2 Hz limit cycle.

When only one input group keeps its oscillation, arm_qd alone or tip_vel alone reproduces most of the action ripple (for example up to 0.09-0.16 in wr1 and 0.06 in el0). Joint positions and errors alone give only a few thousandths on the arm joints, and action history is moderate. This points to velocity feedback, which is exactly zero at rest and so can be changed without moving where the arm settles. Before editing I want an offline test bed, so I will fit a data model of the real command-to-joint response (dead time plus a cubic trajectory restarted by each logged command) and check how well it predicts measured joint motion from the logged commands.

```python
from scipy.optimize import least_squares
def cubic(q0,v0,p,D,s):
    # Hermite from (q0,v0) to (p,0) over D, evaluated at time s
    u = np.clip(s/D,0,1)
    h00=2*u**3-3*u**2+1; h10=u**3-2*u**2+u; h01=-2*u**3+3*u**2
    r = h00*q0 + h10*D*v0 + h01*p
    dh00=(6*u**2-6*u)/D; dh10=(3*u**2-4*u+1); dh01=(-6*u**2+6*u)/D
    rv = np.where(s<D, dh00*q0 + dh10*v0 + dh01*p, 0.0)
    return r, rv
class SpotArm:
    def __init__(self, q0, v0, d, tau, Dscale, h=0.002):
        self.d, self.tau, self.Ds, self.h = d, tau, Dscale, h
        self.t = 0.0
        self.q = np.array(q0,float); self.v=np.array(v0,float)
        self.seg=(0.0, self.q.copy(), np.zeros_like(self.q), self.q.copy(), 0.2)
        self.queue=[]
    def send(self, ts, p, D):
        self.queue.append((ts+self.d, np.array(p,float), D*self.Ds))
    def advance(self, tnew):
        while self.t < tnew - 1e-9:
            h = min(self.h, tnew-self.t)
            while self.queue and self.queue[0][0] <= self.t + 1e-9:
                ta,p,D = self.queue.pop(0)
                t0,q0,v0,pp,DD = self.seg
                r,rv = cubic(q0,v0,pp,DD,self.t-t0)
                self.seg=(self.t, r, rv, p, D)
            t0,q0,v0,pp,DD = self.seg
            r,rv = cubic(q0,v0,pp,DD,self.t+h-t0)
            tau = self.tau
            a = 1-np.exp(-h/np.maximum(tau,1e-4))
            qn = self.q + a*(r-self.q)
            self.v = (qn-self.q)/h
            self.q = qn
            self.t += h
        return self.q, self.v
def replay(x, d, tau, Ds, horizon=None):
    t0 = x['loop_t'][0]
    tm = x['loop_t']-t0
    q = x['q']; qd = x['qd']
    st = x['sent_t']-t0
    arm = SpotArm(q[0], qd[0], d, tau, Ds)
    arm.seg=(0.0, q[0].copy(), qd[0].copy(), x['sent'][0].copy(), 0.2)
    new = np.r_[True, np.diff(st)!=0]
    cmds = [(st[k], x['sent'][k]) for k in range(len(st)) if new[k]]
    for ts,p in cmds:
        if ts > -0.0: arm.send(ts,p,0.2)
    out=[q[0].copy()]; outv=[qd[0].copy()]
    for k in range(1,len(tm)):
        qq,vv = arm.advance(tm[k])
        out.append(qq.copy()); outv.append(vv.copy())
    return np.array(out), np.array(outv)
sel = [1,2,5,9]
def resid(pr, sel, j=None):
    d,tau,Ds = pr
    r=[]
    for i in sel:
        x = {k:v[:260] for k,v in tlogs[i].items()}
        o,ov = replay(x, d, tau, Ds)
        r.append(((ov - x['qd'])[10:]).ravel())
    return np.concatenate(r)
for pr in [(0.03,0.001,1.0),(0.05,0.001,1.0),(0.03,0.04,1.0),(0.05,0.03,1.0),(0.04,0.02,1.0)]:
    r = resid(pr, [1])
    ref = tlogs[1]['qd'][10:260].ravel()
    print(pr, 'vel R2', 1-np.sum(r**2)/np.sum(ref**2))
sol = least_squares(resid, x0=[0.035,0.02,1.0], args=(sel,), bounds=([0.0,0.0005,0.6],[0.12,0.15,1.8]), diff_step=0.05)
print('fit', sol.x)
for i in range(20):
    x = tlogs[i]
    o,ov = replay(x, *sol.x)
    print(i, 'vel R2', np.round(1-np.sum((ov-x['qd'])[10:]**2,0)/np.sum(x['qd'][10:]**2,0),2), 'pos rmse', np.round(np.sqrt(np.mean((o-x['q'])[10:]**2,0)),4))
```