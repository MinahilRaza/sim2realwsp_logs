HYPOTHESIS: the policy reads the task phase/gripper timing from the joint-velocity pattern; the target's 2-step action delay and ~0.72× arm speed put velocities out of the training range, so it closes too high and while still laterally off-centre; the velocity rescale fixes the timing, and a closed-loop replay model is needed to judge lateral precision and compare alternatives.

Conventions are mostly settled: milk_to_eef_pos = R_eef(t−1)ᵀ(milk − eef) at lag 1 (1 cm max error left — I will test which of eef/milk is lagged), milk_to_eef_quat = inv(eef_quat)·milk_quat at lag 1, eef_quat_site = eef_quat·Rz(−90°), gripper_qvel is a finite difference, and joint_acc correlates 0.993 with the velocity finite difference but with ratio 0.66, so it is probably the instantaneous acceleration at the end of the control step, which a dynamics model can reproduce. I now fit the arm model per environment — a decoupled second-order impedance law q̈ = kp(q*−q) − kd q̇ with q* = q_{t−d} + 0.05·a_{t−d}, exact integration over the 50 ms step — with kp, kd (and delay d) as the only fitted parameters, and check the one-step prediction error of q and v and whether the model's end-of-step acceleration matches the recorded joint_acc. I expect kp≈50, kd≈14, d=0 for training and roughly kp≈25, d=2 for the target.

```python
from scipy.linalg import expm
from scipy.optimize import least_squares
def step_mats(kp,kd,dt=0.05):
    A=np.array([[0,1],[-kp,-kd]]); M=expm(np.block([[A,np.array([[0],[kp]])],[np.zeros((1,3))]])*dt)
    return M[:2,:2], M[:2,2]   # x_{t+1} = Phi x_t + Gam * q*
def transitions(o,a,d):
    q=o[:,:,jp]; v=o[:,:,jv]; T=q.shape[1]
    t=np.arange(max(d,1)+1,T-1)
    qs=q[:,t-d]+0.05*a[:,t-d,:7]   # target applied at step t (delayed command)
    return q[:,t],v[:,t],qs,q[:,t+1],v[:,t+1]
def resid(p,o,a,d,sub=3):
    kp,kd=p; Phi,Gam=step_mats(kp,kd); q,v,qs,q1,v1=transitions(o[::sub],a[::sub],d)
    pq=Phi[0,0]*q+Phi[0,1]*v+Gam[0]*qs; pv=Phi[1,0]*q+Phi[1,1]*v+Gam[1]*qs
    return np.concatenate([(pq-q1).ravel()*20,(pv-v1).ravel()])
for name,o,a in [('train',tr['obs'],tr['actions']),('target',tg['obs'],tg['actions'])]:
    for d in [0,1,2,3]:
        r=least_squares(resid,[40,12],args=(o,a,d),bounds=([1,0.1],[500,100]))
        kp,kd=r.x; Phi,Gam=step_mats(kp,kd); q,v,qs,q1,v1=transitions(o,a,d)
        pv=Phi[1,0]*q+Phi[1,1]*v+Gam[1]*qs; pq=Phi[0,0]*q+Phi[0,1]*v+Gam[0]*qs
        r2v=1-((pv-v1)**2).sum()/((v1-v1.mean())**2).sum(); rmse_q=np.sqrt(((pq-q1)**2).mean())
        print(f'{name} delay {d}: kp {kp:.1f} kd {kd:.2f} (2*sqrt(kp)={2*np.sqrt(kp):.2f}) | R2 v {r2v:.4f} rmse q {rmse_q:.5f} rmse v {np.sqrt(((pv-v1)**2).mean()):.4f}')
```