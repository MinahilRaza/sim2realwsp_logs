HYPOTHESIS: the gripper fingers respond differently in the target (different finger actuator speed or force), which shows up first as a gripper_qvel/gripper_qpos difference before the arm trajectories diverge.

The crash was my indexing: `O[e,:,slice]` already returns shape (500,1), so the second index went out of bounds. The divergence table is still informative. In the first 10 steps, the arm positions are nearly identical (joint_pos z-diff 0.002), but gripper_qvel already differs by 0.54 standard deviations, and joint_vel and joint_acc differ too. Arm trajectories only drift apart after step 30. That ordering points to the gripper (or the arm–gripper dynamics) as the source, with the later handle and pull behaviour being a consequence. Next I'll look directly at the gripper: finger position and velocity over the first 40 steps in both environments next to the commanded a7, and fit the finger's response to the command. I'll also fix the failing-episode printout.

```python
import numpy as np
def col(O, e, name): return O[e,:,F[name]][:,0] if False else O[e][:,F[name]]
# gripper trajectories, first steps
gq_tr = O_tr[:,:,F['gripper_qpos']]; gq_tg = O_tg[:,:,F['gripper_qpos']]
gv_tr = O_tr[:,:,F['gripper_qvel']]; gv_tg = O_tg[:,:,F['gripper_qvel']]
np.set_printoptions(linewidth=200, precision=4, suppress=True)
print('t   a7_tr a7_tg | q0_tr q0_tg | q1_tr q1_tg | v0_tr v0_tg')
for t in list(range(0,16))+[20,25,30,40,50,60,80,100,150,200,300,499]:
    print(t, '%.2f %.2f | %.4f %.4f | %.4f %.4f | %.4f %.4f'%(A_tr[:,t,7].mean(),A_tg[:,t,7].mean(), gq_tr[:,t,0].mean(),gq_tg[:,t,0].mean(), gq_tr[:,t,1].mean(),gq_tg[:,t,1].mean(), gv_tr[:,t,0].mean(),gv_tg[:,t,0].mean()))
# finger response model: dq_{t+1} vs q_t, a7_t  (per env)
def fit(gq, A, gv):
    X=[];Y=[]
    q = gq[:,:,0]-gq[:,:,1]  # opening width proxy
    a = A[:,:,7]
    return q, a
for nm,gq,A in [('train',gq_tr,A_tr),('target',gq_tg,A_tg)]:
    q0=gq[:,:-1,0]; q1=gq[:,1:,0]; a=np.clip(A[:,:-1,7],-1,1)
    M=np.c_[q0.ravel(), a.ravel(), np.ones(q0.size)]
    c,res,_,_=np.linalg.lstsq(M,q1.ravel(),rcond=None)
    print(nm,'q0_{t+1} = %.3f q0_t + %.4f a7 + %.4f'%tuple(c), ' resid sd', np.std(q1.ravel()-M@c))
# failing target episodes (fixed indexing)
for e in [1,5,14]:
    h = O_tg[e][:,F['hinge_qpos']][:,0]; hq=O_tg[e][:,F['handle_qpos']][:,0]
    dist=np.linalg.norm(O_tg[e][:,F['handle_to_eef_pos']],axis=1)
    ht = O_tr[e][:,F['hinge_qpos']][:,0]; hqt=O_tr[e][:,F['handle_qpos']][:,0]
    print('ep',e,'TARGET hinge',h[[100,150,200,300,499]].round(3),'handle',hq[[50,100,150,200,300,499]].round(2),'dist',dist[[100,200,300,499]].round(3))
    print('     TRAIN  hinge',ht[[100,150,200,300,499]].round(3),'handle',hqt[[50,100,150,200,300,499]].round(2))
    print('     a7 tgt', A_tg[e,[50,100,150,200,300,499],7].round(2),'train', A_tr[e,[50,100,150,200,300,499],7].round(2))
    print('     gq0 tgt', gq_tg[e,[50,100,150,200,300,499],0].round(4),'train', gq_tr[e,[50,100,150,200,300,499],0].round(4))
```