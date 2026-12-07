HYPOTHESIS: A constant 3-step action delay plus a 1.5 times stiffer arm controller (kp about 75) destabilises a policy whose joint feedback is nearly bang-bang (gains up to 115 per rad), turning its one-step chatter into a large slow limit cycle that shakes the gripper off the cube and flips the gripper command.

A predictor alone is clearly wrong (radius 1.38-1.57), because it raises the gain of an already over-gained loop. Cutting the output gain makes the loop stable: uniform 0.15-0.25 gives a radius at most about 1.0 everywhere, and the modal cut k*=13 with slow modes at 0.35 gives a median of 0.98-0.99 and p90 at most about 1.0. The diagonal of the modal matrix (0.29, 0.47, 0.13, 0.42, 0.40, 0.41, 0.26) is close to plain per-joint row scaling proportional to 1/|K_ii|, which would be the simpler and more transparent edit, so I include it. Now I check what matters for the task. First, how fast each candidate moves along the recorded training path in approach and lift (commanded velocity projected on the path direction, no rollout). Second, whether the gripper command stays closed in grasped states once shaking stops (counterfactual with zero velocity and acceleration inputs). Candidates must finish the approach and lift well within 500 steps.

```python
Kd=np.abs(np.diag(Kpool)); print('diag pooled K',Kd)
def Drow(kstar,smax): return np.diag(np.minimum(smax,kstar/Kd))
cands={'uniform .15':.15*np.eye(7),'uniform .25':.25*np.eye(7),'modal 13/.5':S_modal(13,.5)[0],'modal 13/.35':S_modal(13,.35)[0],
       'row 13/.5':Drow(13,.5),'row 13/.35':Drow(13,.35),'row 10/.5':Drow(10,.5)}
for k_,Sm in cands.items(): print(k_,np.round(np.diag(Sm),2),rho_tab(Sm,30))
# progress along recorded training path: ratio of projected commanded speed (target plant .192) to recorded joint velocity
def progress(Sm,t0,t1,nsm=3,eps=range(0,100,4),lift=False):
    T=[]
    for i in eps:
        if lift:
            su=tr['is_success'][i]; 
            if not su.any(): continue
            f=int(np.argmax(su)); a0,a1=f-8,f+6
        else: a0,a1=t0,t1
        o=tr['obs'][i,a0:a1].astype(float); y=pre_out(W,o)[:,:7]
        ysm=np.stack([np.convolve(y[:,j],np.ones(2*nsm+1)/(2*nsm+1),'same') for j in range(7)],1); ysm=ysm[nsm:-nsm]
        v=np.stack([np.convolve(o[:,31+j],np.ones(2*nsm+1)/(2*nsm+1),'same') for j in range(7)],1)[nsm:-nsm]
        u=np.clip(ysm@Sm.T,-1,1)*.192; sp=(u*v).sum(1)/np.maximum((v*v).sum(1),1e-6)  # speed ratio along path
        T.append(len(sp)/np.maximum(sp,0.02).sum()*1.0 if False else np.mean(1/np.maximum(sp,.05)))
    return np.round(np.percentile(T,[10,50,90]),2)
for k_,Sm in {'orig':np.eye(7),**cands}.items():
    print(k_,'time stretch: approach 5-45',progress(Sm,5,45),' 45-80',progress(Sm,45,80),' 80-97',progress(Sm,78,97),' lift',progress(Sm,0,0,lift=True))
# a7 counterfactuals in lifted states
for n,d in (('train',tr),('target',te)):
    m=d['is_success'].copy(); m[:,:120]=False; o=d['obs'][m].astype(float); r=np.random.default_rng(0).choice(len(o),min(3000,len(o)),replace=False); o=o[r]
    y0=pre_out(W,o)[:,7]; o2=o.copy(); o2[:,31:45]=0; o2[:,58:60]=0; y1=pre_out(W,o2)[:,7]
    o3=o.copy(); o3[:,31:45]=0; y2=pre_out(W,o3)[:,7]
    print(n,'lifted a7: as recorded mean %.2f frac<0 %.3f | v,acc=0 mean %.2f frac<0 %.3f | v,acc,gripvel=0 mean %.2f frac<0 %.3f'%(y0.mean(),(y0<0).mean(),y2.mean(),(y2<0).mean(),y1.mean(),(y1<0).mean()))
# a7 sensitivity by field in lifted states
o=tr['obs'][tr['is_success']][::997][:30].astype(float); D={}
base=np.array([pre_out(W,x[None])[0,7] for x in o])
for nm,sl in F.items():
    g=[]
    for x in o:
        z=x.copy(); z[sl]=x[sl]+np.sqrt(NORM['obs_var'][sl])*0.2; w=x.copy(); w[sl]=x[sl]-np.sqrt(NORM['obs_var'][sl])*0.2
        g.append((pre_out(W,z[None])[0,7]-pre_out(W,w[None])[0,7])/.4)
    D[nm]=(round(float(np.mean(g)),2),round(float(np.std(g)),2))
print('a7 slope per +1 sd of whole field (mean,std over states):',D)
```