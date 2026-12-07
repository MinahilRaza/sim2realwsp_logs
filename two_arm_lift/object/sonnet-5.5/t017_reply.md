HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's phase-driven descent brings the open fingers to bar height before lateral alignment, so the outer finger lands on top of the raised bar and stalls. The lower pot-bottom-to-handle geometry also shrinks the lift margin.

The joint motion is almost exactly linear and identical across joints: dq ≈ 0.0343·v + 0.00255·a, v' ≈ 0.445·v + 0.087·a. Residuals are tiny for joints 0-5 and somewhat larger for wrist joints 4 and 6. This is the mass-matrix-decoupled impedance controller, so a free-space data model of the arms is reliable. To replay the policy closed-loop in free space, I also need models for:
- the observed joint_acc (only 0.9 correlated with the finite difference),
- the gripper finger state,
- the eef quaternions (FK rotation times a fixed offset, checked against the data).

I'll fit these, then replay the policy closed-loop from recorded initial states in both the training and target pot geometry. I'll compare the predicted eef paths with the recordings for steps 0-15, before any contact. Errors of a few mm would validate the surrogate for evaluating approach-phase edits.

```python
from scipy.spatial.transform import Rotation as Rot
# quaternion offsets
def fit_quat(r, sl):
    P=P0 if r==0 else P1; qs=slice(19,26) if r==0 else slice(69,76)
    q=O_tr[:,:60:3,qs].reshape(-1,7); qo=O_tr[:,:60:3,sl].reshape(-1,4)
    _,R=fk_full(q,P)
    Ro=Rot.from_quat(qo).as_matrix()
    # R_off = R^T Ro averaged
    M=np.einsum('nji,njk->ik',R,Ro); U,_,Vt=np.linalg.svd(M); Roff=U@Vt
    pred=Rot.from_matrix(R@Roff).as_quat()
    # sign alignment
    s=np.sign((pred*qo).sum(1,keepdims=True)); err=np.abs(pred*s-qo).max()
    return Roff, err, np.mean(np.sign((pred*qo).sum(1))>0)
QOFF={}
for r in (0,1):
    for nm,sl in [('eef_quat',slice(57,61) if r==0 else slice(107,111)),('quat_site',slice(61,65) if r==0 else slice(111,115))]:
        Roff,err,sgn=fit_quat(r,sl); QOFF[(r,nm)]=Roff; print(r,nm,'max err',err.round(4),'frac same sign',sgn); print(Roff.round(3))
# joint acc model: acc_{t+1} ~ c1 v_t + c2 a_t + c3 v_{t+1}
ACCM={}
for r in (0,1):
    qs=19 if r==0 else 69; vs=qs+21; accs=qs+28; ac=0 if r==0 else 8
    cs=[]
    for j in range(7):
        v=O_tr[:,0:16,vs+j]; a=A_tr[:,0:15,ac+j]; acc=O_tr[:,1:16,accs+j]
        X=np.stack([v[:,:-1].ravel(),a.ravel()],1); y=acc.ravel()
        c,_,_,_=np.linalg.lstsq(X,y,rcond=None); cs.append(c)
        if j in (0,3,6): print('acc r',r,'j',j,c.round(3),'res',(y-X@c).std().round(3),'std',y.std().round(3))
    ACCM[r]=np.array(cs)
# gripper model: fingers qpos (2), qvel (2) vs grip action (free fingers: steps 0..15)
GM={}
for r in (0,1):
    gs=65 if r==0 else 115; ga=7 if r==0 else 15
    p=O_tr[:,0:16,gs]; v=O_tr[:,0:16,gs+2]; a=A_tr[:,0:15,ga]
    X=np.stack([p[:,:-1].ravel(),v[:,:-1].ravel(),a.ravel(),np.ones(a.size)],1)
    cp,_,_,_=np.linalg.lstsq(X,p[:,1:].ravel(),rcond=None); cv,_,_,_=np.linalg.lstsq(X,v[:,1:].ravel(),rcond=None)
    GM[r]=(cp,cv); print('grip r',r,'p',cp.round(4),'v',cv.round(4),'res p',(p[:,1:].ravel()-X@cp).std().round(5))
```