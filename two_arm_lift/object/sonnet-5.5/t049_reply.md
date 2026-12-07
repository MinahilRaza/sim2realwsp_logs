HYPOTHESIS: The 1.2x larger target pot raises the handle bar 2.8 cm and moves it 1.4 cm outward. The policy's descent is essentially feedforward, a function of its joint configuration, with almost no feedback on handle height. Starting 2.8 cm closer to the bar, the gripper reaches bar height while still 4-5 cm inward and lands on the bar.

Run 48 confirmed height feedback is also absent late in the approach. A consistent 2.8 cm upward arm shift changes the commanded z by only +0.001 to -0.0004 per step against a baseline descent of about 0.013-0.017. The policy's descent amount is therefore determined by its perceived joint configuration.

This suggests a principled perception fix. Make the network perceive the scene, arm and handles, shifted down by the change in handle height, so its learned configuration-based descent ends 2.8 cm higher in reality. Each joint-angle shift is an exact linear map on (q, cos q, sin q), so it can be written into W0/b0.

To test any approach-phase edit offline without a simulator, I need a data-fitted kinematic model. It needs per-joint tracking dynamics from actions, plus Panda forward kinematics checked against the recorded grip-site positions, so I can roll the policy forward during the pre-contact approach. This run fits and validates both. It also double-checks the odd zero effect of eef_pos.

```python
# (a) eef_pos sensitivity sanity check
s = OBS_FIELDS['robot0_eef_pos']; print('eef slice', s, 'g0 slice', OBS_FIELDS['gripper0_to_handle0'])
o2 = O.copy(); o2[:, 56] += 0.028
print('eef z only: max |d action|', np.abs(policy_act(W,o2)-policy_act(W,O)).max().round(4))
# (b) joint tracking dynamics model (data model): dq_{t+1} = A*dq_t + B*0.05*a_t, per joint, pre-contact steps
def fit_dyn(D, r, tmax=30):
    q = D['obs'][:, :tmax+2, 19+50*r:26+50*r]; a = D['actions'][:, :tmax+1, 8*r:8*r+7]*0.05
    dq = q[:,1:]-q[:,:-1]
    A=[];B=[];R2=[]
    for j in range(7):
        X = np.stack([dq[:,:-1,j].ravel(), a[:,1:tmax+1,j].ravel()],1); y = dq[:,1:,j].ravel()
        c,_,_,_ = np.linalg.lstsq(X,y,rcond=None); A.append(c[0]); B.append(c[1])
        R2.append(1-((y-X@c)**2).sum()/((y-y.mean())**2).sum())
    return np.array(A),np.array(B),np.array(R2)
for r in (0,1):
    A,B,R2 = fit_dyn(tr,r); print('robot',r,'A',A.round(3),'B',B.round(3),'R2',R2.round(3))
# (c) Panda FK (remembered DH; assumption to verify)
DH_a=[0,0,0,0.0825,-0.0825,0,0.088]; DH_d=[0.333,0,0.316,0,0.384,0,0]; DH_al=[0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2]
def fk_local(q, L):
    T = np.broadcast_to(np.eye(4), q.shape[:-1]+(4,4)).copy()
    for j in range(7):
        ca,sa = np.cos(DH_al[j]),np.sin(DH_al[j]); ct,st = np.cos(q[...,j]),np.sin(q[...,j])
        M = np.zeros(q.shape[:-1]+(4,4))
        M[...,0,0]=ct; M[...,0,1]=-st; M[...,0,3]=DH_a[j]
        M[...,1,0]=st*ca; M[...,1,1]=ct*ca; M[...,1,2]=-sa; M[...,1,3]=-sa*DH_d[j]
        M[...,2,0]=st*sa; M[...,2,1]=ct*sa; M[...,2,2]=ca; M[...,2,3]=ca*DH_d[j]
        M[...,3,3]=1
        T = T@M
    return T[...,:3,3] + L*T[...,:3,2]
from scipy.optimize import least_squares
def fit_fk(r):
    q = tr['obs'][:, ::5, 19+50*r:26+50*r].reshape(-1,7); p = tr['obs'][:, ::5, 54+50*r:57+50*r].reshape(-1,3)
    def res(th):
        yaw,L,ox,oy,oz = th; c,s_=np.cos(yaw),np.sin(yaw); Rz=np.array([[c,-s_,0],[s_,c,0],[0,0,1]])
        return ((fk_local(q,L)@Rz.T)+np.array([ox,oy,oz])-p).ravel()
    th0=[np.pi/2 if r==0 else -np.pi/2, 0.2, 0, -0.56 if r==0 else 0.56, 0.912]
    sol = least_squares(res, th0); e = res(sol.x).reshape(-1,3)
    return sol.x, np.abs(e).max(0), np.sqrt((e**2).mean(0))
for r in (0,1):
    th,mx,rms = fit_fk(r); print('FK robot',r,'yaw,L,base',np.round(th,4),'max err',mx.round(4),'rms',rms.round(5))
```