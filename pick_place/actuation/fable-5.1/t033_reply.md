HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm (2-step dead time + half stiffness) responds with only ≈0.62× the velocity for the same commands, so the cue fires too early and the coordination breaks.

With the uniform physical plant (ω = 7.07 training, ω = 5 + 2-step delay target) the surrogate's eef path error falls to 0.8–0.9 cm and the close timing is reproduced within a few steps in many episodes, but after the point where the real fingers touch the carton the surrogate has no contact and the hand keeps descending. To evaluate the whole pick-and-place I add a simple geometric grasp/release/collision model (carton as a 5 cm box: it is grasped when the closing pads reach its sides while it lies between the open fingers and within the pad height; it is pushed/failed when the hand descends onto it without straddling it; it moves with the hand while grasped and drops when released). I validate this surrogate by running the original policy from all 100 training initial states (training plant) and the 20 target states (target plant): it should give roughly the recorded phase times and success rates (86% vs 55%).

```python
HALF_W=0.025; HALF_H=0.08
class TaskSurrogate(Surrogate3):
    def run(self, obs0, T=500, Wpol=None, verbose=False):
        Wp = Wpol if Wpol is not None else self.W
        q=obs0[14:21].copy(); v=obs0[35:42].copy(); vprev=v.copy(); f=obs0[60]; p=f; fv=obs0[62]
        milk_pos=obs0[7:10].copy(); milk_quat=obs0[10:14].copy(); mprev=milk_pos.copy(); mqprev=milk_quat.copy()
        z0=milk_pos[2]; A=np.zeros((T+4,7)); grasped=False; rel_g=None; collided=False; phases=np.zeros((T,6),bool); log=[]
        O=np.zeros((T,64)); ACT=np.zeros((T,8))
        for t in range(T):
            if t==0: o=obs0.copy(); eef=obs0[49:52].copy(); Re=quat_to_R(obs0[52:56])
            else:
                o,eef=self.obs(q,v,vprev,f,fv,milk_pos,milk_quat,mprev,mqprev,False); Re=quat_to_R(o[52:56])
            a=policy_act(Wp, o[None])[0]; O[t]=o; ACT[t]=a; A[t+4]=a[:7]
            # plant
            vn=self.AB[:,0]*v+self.AB[:,1]*A[t+4-self.d]; qn=q+0.05*(v+vn)/2
            s=np.sign(a[7]) if abs(a[7])>1e-6 else 0.0
            p=np.clip(p-0.004*s,0,0.04); fn=f+0.35*(p-f)
            # new hand pose
            Tfl=fk_flange(qn); Rf=Tfl[:3,:3]; eef_n=Tfl[:3,3]+BASE+Rf@TOOL; Re_n=Rf@Roff
            mprev=milk_pos.copy(); mqprev=milk_quat.copy()
            if grasped:
                if fn>HALF_W+0.002 and p>f:  # opening -> release: carton drops straight down
                    grasped=False; milk_pos=milk_pos.copy(); milk_pos[2]=z0; 
                else:
                    fn=HALF_W; milk_pos=eef_n+Re_n@rel_g; milk_quat=R_to_quat(Re_n@Rrel_g); 
                    if milk_quat[3]<0: milk_quat=-milk_quat
            else:
                rel=Re_n.T@(milk_pos-eef_n); dz=eef_n[2]-milk_pos[2]; offy=abs(rel[1]); offx=abs(rel[0])
                in_h = (-0.06<dz<0.10)
                between = in_h and offx<0.03 and (offy+HALF_W<fn+0.003)
                if in_h and np.hypot(rel[0],rel[1])<0.05 and not between and not collided:
                    collided=True  # hand descends onto carton without straddling it
                if between and fn<=offy+HALF_W+0.0015 and p<f:
                    grasped=True; fn=HALF_W
                    # recentre carton along closing axis
                    rel_c=rel.copy(); rel_c[1]=0.0; milk_pos=eef_n+Re_n@rel_c; rel_g=rel_c; Rrel_g=Re_n.T@quat_to_R(milk_quat)
            fvn=0.87*(fn-f)/0.05
            vprev=v; v=vn; q=qn; f=fn; fv=fvn
            # phases after step
            d_grip=np.linalg.norm(eef_n-milk_pos); over=(-0.095<milk_pos[0]<0.10) and (0.035<milk_pos[1]<0.28)
            placed = over and 0.80<milk_pos[2]<0.90
            phases[t]=[d_grip<0.05, grasped, grasped and milk_pos[2]>z0+0.05, grasped and over, placed, placed and d_grip>0.042]
        first=np.array([np.argmax(phases[:,k]) if phases[:,k].any() else -1 for k in range(6)])
        return dict(success=bool(phases[-1,5]), first=first, collided=collided, O=O, ACT=ACT, milk_final=milk_pos)
TS_tr = TaskSurrogate(AB_tr2,0,W); TS_tg = TaskSurrogate(AB_tg2,2,W)
import time; t0=time.time()
rows=[]
for e in range(100):
    r=TS_tr.run(tr['obs'][e,0]); rows.append(dict(ep=e, env='train', succ=r['success'], coll=r['collided'], **{n:r['first'][k] for k,n in enumerate(pn)}, rec_succ=int(tr['success'][e]), rec_grasp=tr['phase_first_step'][e,1]))
print('time per ep', (time.time()-t0)/100)
for e in range(20):
    r=TS_tg.run(tg['obs'][e,0]); rows.append(dict(ep=e, env='target', succ=r['success'], coll=r['collided'], **{n:r['first'][k] for k,n in enumerate(pn)}, rec_succ=int(tg['success'][e]), rec_grasp=tg['phase_first_step'][e,1]))
sur=pd.DataFrame(rows)
for env_ in ['train','target']:
    d=sur[sur.env==env_]; print(env_, 'surrogate success %.2f (recorded %.2f), collided %.2f, grasp reached %.2f median grasp step %.0f (rec %.0f), lift %.2f place %.2f'%(d.succ.mean(), d.rec_succ.mean(), d.coll.mean(), (d.grasp>=0).mean(), d.grasp[d.grasp>=0].median(), d.rec_grasp[d.rec_grasp>=0].median(), (d.lift>=0).mean(), (d.place>=0).mean()))
print(sur[sur.env=='target'].to_string())
```