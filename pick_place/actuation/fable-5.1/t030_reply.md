HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm (2-step dead time + half stiffness) responds with only ≈0.62× the velocity for the same commands, so the cue fires too early and the coordination breaks.

The only difference was the initial joint_acc: the recorded obs[0] contains a reset transient (acc 4.5 rad/s² on joint 1), which my surrogate zeroed, and that changes the first action. I will use the recorded obs[0] as the first observation and re-validate the surrogate on the 20 matched episodes in both plants (close timing/height and eef path error), and also verify the acc model on the first recorded steps.

```python
# verify acc model at early steps
e=0; v=tr['obs'][e,:,35:42]; acc=tr['obs'][e,:,42:49]
print('rec acc[1]', np.round(acc[1],3), ' model 0.689*(v1-v0)/dt', np.round(0.689*(v[1]-v[0])/0.05,3))
print('rec acc[2]', np.round(acc[2],3), ' model', np.round(0.689*(v[2]-v[1])/0.05,3))
class Surrogate3(Surrogate2):
    def run(self, obs0, T=None, Wpol=None):
        T = T or self.T; Wp = Wpol if Wpol is not None else self.W
        q=obs0[14:21].copy(); v=obs0[35:42].copy(); vprev=v.copy(); f=obs0[60]; p=f; fv=obs0[62]
        milk_pos=obs0[7:10].copy(); milk_quat=obs0[10:14].copy(); mprev=milk_pos.copy(); mqprev=milk_quat.copy()
        A=np.zeros((T+4,7)); O=np.zeros((T,64)); ACT=np.zeros((T,8)); EEF=np.zeros((T,3))
        for t in range(T):
            if t==0: o=obs0.copy(); eef=obs0[49:52].copy()
            else: o,eef=self.obs(q,v,vprev,f,fv,milk_pos,milk_quat,mprev,mqprev,False)
            a=policy_act(Wp, o[None])[0]; O[t]=o; ACT[t]=a; EEF[t]=eef; A[t+4]=a[:7]
            vn=self.AB[:,0]*v+self.AB[:,1]*A[t+4-self.d]; qn=q+0.05*(v+vn)/2
            s=np.sign(a[7]) if abs(a[7])>1e-6 else 0.0
            p=np.clip(p-0.004*s,0,0.04); fn=f+0.35*(p-f); fvn=0.87*(fn-f)/0.05
            vprev=v; v=vn; q=qn; f=fn; fv=fvn; mprev=milk_pos.copy(); mqprev=milk_quat.copy()
        return O, ACT, EEF
S_tr = Surrogate3(AB_tr, 0, W); S_tg = Surrogate3(AB_tg, 2, W)
def validate(S_tr, S_tg, Wp=None, verbose=True):
    res_tr=[]; res_tg=[]; errs=[]
    for e in range(20):
        O1,A1,E1 = S_tr.run(tr['obs'][e,0], Wpol=Wp); O2,A2,E2 = S_tg.run(tg['obs'][e,0], Wpol=Wp)
        c1=close_stats(O1,A1); c2=close_stats(O2,A2); res_tr.append(c1); res_tg.append(c2)
        n1=max(min(int(dtr.t_close[e]), c1[0] if c1[0]>0 else 200),10); n2=max(min(int(dtg.t_close[e]), c2[0] if c2[0]>0 else 200),10)
        err1=np.linalg.norm(E1[:n1]-tr['obs'][e,:n1,49:52],axis=1).mean(); err2=np.linalg.norm(E2[:n2]-tg['obs'][e,:n2,49:52],axis=1).mean(); errs.append((err1,err2))
        if verbose: print(f"{e:2d} | {int(dtr.t_close[e]):3d} {dtr.dz_close[e]:.3f} {dtr.dxy_close[e]:.3f} | {c1[0]:3d} {c1[1]:.3f} {c1[2]:.3f} | {int(dtg.t_close[e]):3d} {dtg.dz_close[e]:.3f} {dtg.dxy_close[e]:.3f} | {c2[0]:3d} {c2[1]:.3f} {c2[2]:.3f} | {err1:.3f} {err2:.3f}")
    res_tr=np.array(res_tr); res_tg=np.array(res_tg); errs=np.array(errs)
    print('median sur train close: t %.0f dz %.3f dxy %.3f | rec: t %.0f dz %.3f dxy %.3f | path err %.3f'%(np.median(res_tr[:,0]),np.nanmedian(res_tr[:,1]),np.nanmedian(res_tr[:,2]), dtr.t_close[:20].median(), dtr.dz_close[:20].median(), dtr.dxy_close[:20].median(), errs[:,0].mean()))
    print('median sur target close: t %.0f dz %.3f dxy %.3f | rec: t %.0f dz %.3f dxy %.3f | path err %.3f'%(np.median(res_tg[:,0]),np.nanmedian(res_tg[:,1]),np.nanmedian(res_tg[:,2]), dtg.t_close.median(), dtg.dz_close.median(), dtg.dxy_close.median(), errs[:,1].mean()))
    return res_tr, res_tg
print('ep | rec train (t,dz,dxy) | sur train | rec target | sur target | path err tr/tg')
r1,r2 = validate(S_tr,S_tg)
```