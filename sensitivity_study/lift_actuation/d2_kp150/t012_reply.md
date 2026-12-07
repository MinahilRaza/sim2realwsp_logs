HYPOTHESIS: The 2-step delay plus the 1.2-1.4x stronger arm turn the policy's high-gain velocity and position feedback into a limit cycle of about 7 steps. The "phys lead+pending" edit should remove the oscillation, but whether the gripper then closes at the right place is unresolved.

With the full spectrum the candidate still holds. The oscillatory radius is 0.872 (train states) and 0.846 (target states) with no state above 1. It stays below 1 at delay 1 and on the train plant, but at delay 3 15% and 4% of states are above 1, so the margin doesn't extend to a 3-step delay. The earlier numbers (0.844/0.812) were slightly optimistic because of the blind spot. The largest positive-real mode is 1.000 everywhere, the original included. I read that as clipped joints' integrators but haven't verified it.

Two corrections to my last message. Joint 3 is over-driven, not under-driven: mean a3 is 0.92 against an intended 0.69, and the original itself was 0.81. Clipping blocks the correction there: joints 1 and 3 run saturated in the reach, so the 0.85 speed restoration doesn't reach them and the approach stays faster than in training. The error at t+2 is now lower than at t (0.144 against 0.164 reach, 0.149 against 0.163 grasp), as a predictor should show.

The gripper is the open risk. On target observations sustained closing moves in both directions: 87 to 63 in seed 3, 70 to 60 in seed 4, but 70 to 85 in seed 13. The first is a jump of 24 steps. I will compare where the cube is relative to the gripper when closing would take effect (2 steps later), against the training onset positions over 100 episodes and by success/failure. I save the candidate as an interim copy only. If onsets in the target fall outside the training range, the gripper pathway needs its own edit before anything is final.

```python
import shutil
def onset(o,a7,d): # first sustained close; returns step and offset of gripper relative to cube at the step it takes effect
    t=clos_time(a7); r=[]
    for i,s in enumerate(t):
        if s<0: r.append([np.nan]*4); continue
        te=min(s+d,o.shape[1]-1); g=o[i,te,7:10]; r.append([s,np.linalg.norm(g),g[2],np.linalg.norm(g[:2])])
    return np.array(r)
on_tr=onset(tro,tr['actions'][...,7].astype(float),0); q=lambda x:np.round(np.nanquantile(x,[.05,.25,.5,.75,.95],axis=0),4)
print('columns: step, |g2c|, g2c z, g2c xy (m)\nTRAIN original, all 100 (quantiles 5/25/50/75/95)\n',q(on_tr)); print('  successes mean',np.nanmean(on_tr[tr['success']],0).round(4),' failures mean',np.nanmean(on_tr[~tr['success']],0).round(4))
oT=tg['actions'][...,7].astype(float); on_o=onset(tgo,oT,2)
print('TARGET original actions, +2 steps: successes',np.nanmean(on_o[tg['success']],0).round(4),' failures',np.nanmean(on_o[~tg['success']],0).round(4))
for nm in ('alpha0.25 comp (run 9)','phys, lead + pending'):
    a7=np.clip(policy_forward(cands[nm],tgo.reshape(-1,60))[5].reshape(20,500,8)[...,7],-1,1); on=onset(tgo,a7,2); lo,hi=np.nanquantile(on_tr[:,1],[.05,.95])
    print('%-24s target, +2 steps: step/|g2c|/z/xy mean %s | |g2c| outside train 5-95%%: %d of 20 | per ep |g2c| %s'%(nm,np.nanmean(on,0).round(4),((on[:,1]<lo)|(on[:,1]>hi)).sum(),np.round(on[:,1],3)))
    a7t=np.clip(policy_forward(cands[nm],tro.reshape(-1,60))[5].reshape(100,500,8)[...,7],-1,1); on2=onset(tro,a7t,0)
    print('   train obs edited: mean',np.nanmean(on2,0).round(4),' (orig)',np.nanmean(on_tr,0).round(4))
# is the closing command itself delay-aware: g2c_z rate around closing, i.e. how far the hand travels in 2 steps
print('hand travel over 2 steps at training onset (mean |d eef|): ', np.round(np.nanmean([np.linalg.norm(tro[i,int(s)+2,45:48]-tro[i,int(s),45:48]) for i,s in enumerate(on_tr[:,0]) if s>0 and s<490]),4),' target original',np.round(np.nanmean([np.linalg.norm(tgo[i,int(s)+2,45:48]-tgo[i,int(s),45:48]) for i,s in enumerate(on_o[:,0]) if s>0 and s<490]),4))
for k in ('W0','b0','W2','b2'): save_edit(k, cands['phys, lead + pending'][k].astype(W[k].dtype))
shutil.rmtree('/work/best_1',ignore_errors=True); shutil.copytree('/work/edited','/work/best_1')
cw=current_weights(); print('saved:',edited(),' max |saved - intended|',max(np.abs(np.asarray(cw[k],float)-cands['phys, lead + pending'][k]).max() for k in ('W0','b0','W2','b2')))
open('/work/notes.md','a').write('\n- Run 12: interim save of "phys lead+pending" (/work/best_1). Full spectrum: 0.872/0.846, frac>1 0 at delay 0-2, 15%/4% of states >1 at delay 3. Joints 1,3 saturated in reach: speed not restored (a3 0.92 vs intended 0.69). Gripper onset under test.\n')
```