HYPOTHESIS: the policy reads the task phase/gripper timing from the joint-velocity pattern; the target arm (fitted kp≈20 vs 50, 2-step command delay) produces 0.72× velocities, out of the training range, so the policy closes too high and off-centre; the velocity rescale fixes the timing, and a closed-loop replay model is needed to judge lateral precision and compare alternatives.

The arm model fits well in both environments: training kp 49.8, kd 15.6, no delay (R² of next velocity 0.964); target kp 19.8, kd 7.4 with a 2-step delay (R² 0.977; other delays fit far worse), confirming "lower stiffness + 100 ms latency" quantitatively. Next I check whether the recorded joint_acc equals the model's end-of-step acceleration kp(q*−q)−kd·v (which would also explain the 0.66 ratio to the finite difference), and fit the finger model (first-order servo tracking a target that ramps at a fixed rate on the sign of the delayed gripper command) on contact-free segments in both environments. Matching these two fields closes the observation generator; a poor acc match would mean I need an ARX fallback for acc.

```python
def acc_check(o,a,kp,kd,d):
    q,v,qs,q1,v1=transitions(o,a,d); acc_model=kp*(qs-q1)-kd*v1
    acc_rec=o[:,max(d,1)+2:o.shape[1],ja]
    c=np.corrcoef(acc_model.ravel(),acc_rec.ravel())[0,1]; ratio=(acc_model*acc_rec).sum()/(acc_model**2).sum()
    print(f'  model end-of-step acc vs recorded joint_acc: corr {c:.3f}, slope {ratio:.3f}, rmse {np.sqrt(((acc_model-acc_rec)**2).mean()):.3f} (acc std {acc_rec.std():.3f})')
print('train'); acc_check(tr['obs'],tr['actions'],49.8,15.58,0)
print('target'); acc_check(tg['obs'],tg['actions'],19.8,7.41,2)
# finger model on contact-free segments
def finger_fit(o,a,d):
    f=o[:,:,gq][...,0]; dist=np.linalg.norm(o[:,:,mp]-o[:,:,ep_pos],axis=-1)
    T=f.shape[1]
    def sim(p,e):
        al,be=p; ff=np.zeros(T); g=f[e,0]; ff[0]=f[e,0]
        for t in range(T-1):
            s=np.sign(a[e,t-d,7]) if t-d>=0 else 0.0
            g=np.clip(g+be*s,0.0,0.04); ff[t+1]=ff[t]+al*(g-ff[t])
        return ff
    def res(p):
        out=[]
        for e in range(0,o.shape[0],max(1,o.shape[0]//10)):
            ff=sim(p,e); m=(dist[e]>0.08)&(np.arange(T)<200)   # contact-free, early part
            out.append((ff-f[e])[m])
        return np.concatenate(out)
    r=least_squares(res,[0.3,0.003],bounds=([0.01,0.0001],[1,0.02]))
    return r.x, np.sqrt((r.fun**2).mean())
for name,o,a in [('train',tr['obs'],tr['actions']),('target',tg['obs'],tg['actions'])]:
    for d in ([0,1] if name=='train' else [1,2,3]):
        p,rm=finger_fit(o,a,d); print(f'{name} finger model delay {d}: alpha {p[0]:.3f}, target ramp {p[1]:.4f}/step, rmse {rm:.4f}')
```