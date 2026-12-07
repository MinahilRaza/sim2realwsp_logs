HYPOTHESIS: the policy relies on strong negative velocity feedback (damping) whose stabilising role depends on a zero command delay; with the 2-step delay and the weaker arm that loop is marginal or unstable for some joints, and the arm's available push force is roughly halved, so the stall threshold in door rotation shifts from about 0.89 to about 0.93.

All stalled target episodes have a small door-rotation angle (0.86-0.92), while successes are at 0.94 or above; the training failures 9 and 11 are also at 0.88-0.89. That is a one-dimensional margin: the same policy stalls on the less favourable door rotations, and the target's changes push the threshold up from about 0.89 to about 0.93, which is consistent with a force or margin shortage and not with random chatter. Next I'll check the stability of the velocity-feedback loop using the exact arm model and the policy's measured velocity Jacobian (7×7): the spectral radius of the closed loop for the training setting (kp 50, delay 0), the target setting (kp 25 and 32, delay 2), and candidate gain changes. I'll also check the rotation threshold across all 100 training episodes.

```python
# 1) rotation vs outcome in all 100 train eps
rot_tr=np.array([door_feats(Otr_all,e)[5] for e in range(100)])
okm=tr['success'].astype(bool)
print('train rot range',rot_tr.min().round(3),rot_tr.max().round(3))
print('train FAIL eps rot:',{e:round(rot_tr[e],3) for e in fail_tr})
for lo,hi in [(0.8,0.9),(0.9,0.95),(0.95,1.0),(1.0,1.2)]:
    m=(rot_tr>=lo)&(rot_tr<hi); print((lo,hi),'n',m.sum(),'train succ',okm[m].mean().round(2) if m.sum() else None)
rot_tg=np.array([door_feats(O_tg,e)[5] for e in range(20)])
for lo,hi in [(0.8,0.9),(0.9,0.95),(0.95,1.0),(1.0,1.2)]:
    m=(rot_tg>=lo)&(rot_tg<hi); print((lo,hi),'n',m.sum(),'target succ',tg['success'][m].mean().round(2) if m.sum() else None)
# 2) damping-loop stability from exact arm model
def arm_ab(kp,dt=0.05):
    w=np.sqrt(kp); E=np.exp(-w*dt); return E*(1-w*dt), E*w*w*dt*0.05   # v1 = alpha v0 + beta*a  (a in [-1,1] units, delta=.05a)
def spec_radius(Dm, kp, delay, scale=1.0):
    al,be=arm_ab(kp); n=7; L=delay+1
    # state: [v_t, v_{t-1}, ..., v_{t-delay}] ; v_{t+1} = al v_t - be*scale*D v_{t-delay}   (a_t=-D v_t applied delay steps later)
    M=np.zeros((n*L,n*L)); M[:n,:n]=al*np.eye(n); M[:n,n*(L-1):n*L]+= -be*scale*Dm
    for k in range(1,L): M[n*k:n*(k+1), n*(k-1):n*k]=np.eye(n)
    # a_t uses v_t, applied at t+delay: v_{t+delay+1} depends v_t -> in companion, x_{t+1}[0]= al v_t + ( -be D) v_{t-delay}  (delay steps back)
    return np.abs(np.linalg.eigvals(M)).max()
Dm=-Dv[:7,:7]*1.0    # a = -Dm v  => Dm=-dA/dv
for lab,(kp,dl) in {'train kp50 d0':(50,0),'target kp25 d2':(25,2),'target kp32 d2':(32,2),'kp50 d2':(50,2)}.items():
    print(lab,'spectral radius',[ (s,round(spec_radius(Dm,kp,dl,s),3)) for s in [0.0,0.25,0.5,1.0,1.5,2.0]])
```