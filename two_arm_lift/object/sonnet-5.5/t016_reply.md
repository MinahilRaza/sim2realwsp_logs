HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's approach is "descend at a phase-driven rate until blocked". With the bar higher and farther out, the outer finger reaches bar height before lateral alignment and lands on it. The network has no pathway that ties descent to handle height (none of the handle-height, proprioceptive-height or lateral inputs produces "descend less" without equally changing the lateral motion).

The lateral perturbation shows correct lateral feedback: about 0.3 mm of outward command per mm of misalignment. But more misalignment also produces more descent, the opposite of "wait until aligned". The network's descent and outward motion are coupled through its joint-space outputs. So the fix has to act on the vertical component of the action, in the hidden units or output pathway, not just on what the network reads.

To evaluate candidate approach edits offline without a simulator, I want a data model of free-space arm motion. The joint impedance controller (kp 50, critically damped, mass-matrix decoupled) should make each joint an approximately linear system: q_{t+1}, qd_{t+1} = f(q_t, qd_t, a_t). I'll fit this per joint by least squares on recorded free-motion steps (a model of the data, not of the policy). I'll validate it by open-loop replay of recorded actions over steps 0-15 against the recorded joint positions, and check how obs joint_acc is defined. If replay error is a few mm at the eef, I can use the model to replay the policy's approach in the target geometry until first bar contact.

```python
dt=0.05
# check joint_acc definition
qd=O_tr[:,:,40:47]; acc=O_tr[:,:,47:54]
fd=(qd[:,1:]-qd[:,:-1])/dt
print('acc vs fd corr', np.corrcoef(acc[:,1:40].ravel(), fd[:,:39].ravel())[0,1], 'ratio', (acc[:,1:40]*fd[:,:39]).sum()/(fd[:,:39]**2).sum())
# fit per-joint linear model on free-motion steps (0..14) of training, both robots
def fit_joint_model(r, t0=0, t1=15):
    qs=19 if r==0 else 69; vs=qs+21; ac=0 if r==0 else 8
    coefs=[]
    for j in range(7):
        q=O_tr[:,t0:t1+1,qs+j]; v=O_tr[:,t0:t1+1,vs+j]; a=A_tr[:,t0:t1,ac+j]
        X=np.stack([v[:,:-1].ravel(), a.ravel()],1)
        yq=(q[:,1:]-q[:,:-1]).ravel(); yv=v[:,1:].ravel()
        cq,_,_,_=np.linalg.lstsq(X,yq,rcond=None); cv,_,_,_=np.linalg.lstsq(X,yv,rcond=None)
        rq=yq-X@cq; rv=yv-X@cv
        coefs.append((cq,cv)); print('r',r,'j',j,'dq=',cq.round(5),'v+=',cv.round(4),'res dq rms',rq.std().round(5),'res v',rv.std().round(4),'| dq std',yq.std().round(4))
    return coefs
JM0=fit_joint_model(0); JM1=fit_joint_model(1)
```