HYPOTHESIS: the policy reads the task phase/gripper timing from the joint-velocity pattern; the target arm (kp≈20 vs 50, 2-step delay) produces 0.72× velocities, out of the training range, so the policy closes too high and off-centre; the velocity rescale fixes the timing, and a closed-loop replay model will be used to judge lateral precision and compare alternatives.

Field-wise, the generated observations match except for quaternion fields with large sporadic errors (eef_quat_site 1.44, milk_to_eef_quat 1.95 — probably sign ambiguity when w≈0), the second finger (the −0.988 ratio does not hold in contact), and milk_to_eef_pos (1.1 cm, possibly when the carton moves); the open-loop dynamics with recorded actions drifts 0.6/1.1/1.5 cm at steps 20/40/60 (uniform kp/kd across joints is approximate). I will (1) check whether the quaternion mismatches occur only where |w| is small (ambiguous sign) and whether milk_to_eef_pos errors occur only when the carton moves, and (2) fit kp, kd per joint (plus the known delay) to see if the open-loop drift shrinks substantially. If the drift stays ~1 cm, I will use the replay only statistically (many episodes, comparing edits by distributions rather than matching individual recorded episodes).

```python
# 1. quaternion ambiguity check
bad_site=[];bad_rel=[];bad_m2e=[]
for e in range(0,100,10):
    for t in range(1,150,7):
        ob=gen_obs_from_rec(tr['obs'],e,t,'train'); rec=tr['obs'][e,t]
        es=np.abs(ob[OBS_FIELDS['eef_quat_site']]-rec[OBS_FIELDS['eef_quat_site']]).max(); er=np.abs(ob[OBS_FIELDS['milk_to_eef_quat']]-rec[OBS_FIELDS['milk_to_eef_quat']]).max(); em=np.abs(ob[m2e]-rec[m2e]).max()
        bad_site.append((es,abs(rec[OBS_FIELDS['eef_quat_site']][3]))); bad_rel.append((er,abs(rec[OBS_FIELDS['milk_to_eef_quat']][3]))); bad_m2e.append((em,np.linalg.norm(tr['obs'][e,t,mp]-tr['obs'][e,t-1,mp])))
bs=np.array(bad_site); br=np.array(bad_rel); bm=np.array(bad_m2e)
print('eef_quat_site: err>0.1 cases: |w| values', np.round(bs[bs[:,0]>0.1,1],3)[:10], ' n', (bs[:,0]>0.1).sum(), ' max err where |w|>0.05:', bs[bs[:,1]>0.05,0].max().round(4))
print('milk_to_eef_quat: err>0.1 cases |w|:', np.round(br[br[:,0]>0.1,1],3)[:10], ' n', (br[:,0]>0.1).sum(), ' max err where |w|>0.05:', br[br[:,1]>0.05,0].max().round(4))
print('milk_to_eef_pos: max err when carton static (moved<1mm):', bm[bm[:,1]<0.001,0].max().round(5), ' when moving:', bm[bm[:,1]>=0.001,0].max().round(4) if (bm[:,1]>=0.001).any() else None)
# finger relation in contact-free states
g=tr['obs'][:,:150,gq].reshape(-1,2); dist=np.linalg.norm(tr['obs'][:,:150,mp]-tr['obs'][:,:150,ep_pos],axis=-1).ravel(); mfree=dist>0.08
print('finger2 vs finger1 (free): ratio median', np.median(g[mfree,1]/g[mfree,0]).round(4), ' max |f2 + f1|', np.abs(g[mfree,1]+g[mfree,0]).max().round(4), ' | in contact: max |f2+f1|', np.abs(g[~mfree,1]+g[~mfree,0]).max().round(4))
# 2. per-joint kp,kd fit
def fit_perjoint(o,a,d):
    q=o[:,:,jp]; v=o[:,:,jv]; T=q.shape[1]; t=np.arange(max(d,1)+1,T-1); qs=q[:,t-d]+0.05*a[:,t-d,:7]
    params=[]
    for j in range(7):
        def res(p):
            Phi,Gam=step_mats(p[0],p[1]); pq=Phi[0,0]*q[::3,t,j]+Phi[0,1]*v[::3,t,j]+Gam[0]*qs[::3,:,j]; pv=Phi[1,0]*q[::3,t,j]+Phi[1,1]*v[::3,t,j]+Gam[1]*qs[::3,:,j]
            return np.concatenate([(pq-q[::3,t+1,j]).ravel()*20,(pv-v[::3,t+1,j]).ravel()])
        r=least_squares(res,[40,12],bounds=([1,0.1],[500,100])); params.append(r.x)
    return np.array(params)
PJ={}
for env,o,a in [('train',tr['obs'],tr['actions']),('target',tg['obs'],tg['actions'])]:
    PJ[env]=fit_perjoint(o,a,ENV[env]['d']); print(env,'per-joint kp:',np.round(PJ[env][:,0],1),' kd:',np.round(PJ[env][:,1],2))
```