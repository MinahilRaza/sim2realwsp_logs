HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach descends on a feed-forward profile (height-controlling joints 1 and 3 have almost no position feedback) that lands the fingertips on the loop, after which the arm stalls pushing down.

The gain matrices show the network does joint-position feedback only on a few joints (arm0: q2; arm1: q0 and q4, all mostly horizontal/yaw-type motions) while the shoulder/elbow joints that set the height have gains near zero, so the descent is feed-forward and cannot be shifted by a joint-perception fiction. The remaining candidate for how the policy modulates its descent is the relative handle vector (ablating it changes actions by 0.14–0.16 and the vertical command by 2–5 mm/step). I now measure the policy's servo matrix d(intended eef motion)/d(rel) in the handle frame (out/side/up) by finite differences on the approach states of both environments, and tabulate the training "policy field" (mean intended vertical command binned by rel-out and rel-up). If the vertical command depends mainly on rel-up (go down when the handle is below) rather than on rel-out, a rel-up perception shift could raise the path; if the policy descends regardless of rel-out, it has no "wait until aligned" behaviour and a new gated term may be unavoidable.

```python
def rel_sens(Oset, which, d=0.01):
    # finite difference of intended motion w.r.t. rel vector components in world frame, then rotate into handle frame
    cols = slice(13,16) if which==0 else slice(16,19)
    base_a=policy_act(W,Oset); base=intended_batch(Oset,base_a,which)
    S=np.zeros((len(Oset),3,3))  # S[n, motion_axis, rel_axis] world
    for k in range(3):
        O2=Oset.copy(); O2[:,cols.start+k]+=d; a2=policy_act(W,O2); S[:,:,k]=(intended_batch(Oset,a2,which)-base)/d
    # rotate into handle frame
    out=np.zeros((len(Oset),3,3))
    for n in range(len(Oset)):
        pot=Oset[n,0:3]; h=Oset[n,7:10] if which==0 else Oset[n,10:13]
        ov=h-pot; ov[2]=0; ov/=np.linalg.norm(ov); R=np.stack([ov,np.array([-ov[1],ov[0],0]),np.array([0,0,1.])])
        out[n]=R@S[n]@R.T
    return out
for which in [0,1]:
    S=rel_sens(O,which)
    print(f'arm {which} TARGET approach: d(motion)/d(rel) [mm/step per cm], rows motion (out,side,up), cols rel (out,side,up):')
    print((S.mean(0)*10).round(2))
# training approach states t=5..30
Otr_ap=o_tr[:,5:31].reshape(-1,119)
for which in [0,1]:
    S=rel_sens(Otr_ap,which)
    print(f'arm {which} TRAIN approach: d(motion)/d(rel):'); print((S.mean(0)*10).round(2))
# policy field in training: intended up-motion binned by rel out and rel up (arm0 and arm1), approach+grasp states t<60
Ofield=o_tr[:,0:60].reshape(-1,119); afield=a_tr[:,0:60].reshape(-1,16)
for which in [0,1]:
    mot=intended_batch(Ofield,afield,which)
    rel=np.array([to_frame(o_tr,e,t,which,o_tr[e,t,13:16] if which==0 else o_tr[e,t,16:19]) for e in range(100) for t in range(60)])
    motf=np.array([to_frame(o_tr,e,t,which,mot[e*60+t]) for e in range(100) for t in range(60)])
    ob=np.digitize(rel[:,0],[-0.01,0.02,0.05,0.08]); ub=np.digitize(rel[:,2],[-0.06,-0.04,-0.02,0.0])
    print(f'arm {which} TRAIN field: mean intended UP motion (mm/step) rows=rel_out bins [<-1,-1..2,2..5,5..8,>8 cm], cols=rel_up bins [<-6,-6..-4,-4..-2,-2..0,>0 cm]; (count)')
    for i in range(5):
        print('  ', ['%6.1f(%d)'%(1000*motf[(ob==i)&(ub==j),2].mean() if ((ob==i)&(ub==j)).sum()>0 else np.nan, ((ob==i)&(ub==j)).sum()) for j in range(5)])
```