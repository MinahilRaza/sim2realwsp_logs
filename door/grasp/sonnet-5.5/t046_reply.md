HYPOTHESIS: the target door may swing back toward closed or hold less well (a restoring spring, different friction or damping on the hinge or handle), so the policy reaches a marginal opening and the final-step success test then fails.

Free-space arm dynamics match (ARX coefficients agree to within a few %). The early difference first appears at t=2 at the 1e-6 rad level and grows about 10× per step, which looks like a tiny perturbation amplified by the policy loop rather than a systematic arm-parameter change. The informative differences are in the contact phase. Target handle and hinge crossings are delayed in some episodes (ep 7 and 9 are late, ep 5 never turns the handle). Ep 1 peaks at hinge 0.295 and then falls to 0.271, which looks like the door drifting back. I'll check per episode in both environments: final and peak hinge, final handle angle, and whether the hinge decreases after its peak (door falling back), plus its velocity once released.

```python
import numpy as np, pandas as pd
def summ(O,A,nm):
    h=O[:,:,F['hinge_qpos']][:,:,0]; hq=O[:,:,F['handle_qpos']][:,:,0]
    q0=O[:,:,F['gripper_qpos']][:,:,0]; q1=O[:,:,F['gripper_qpos']][:,:,1]
    dist=np.linalg.norm(O[:,:,F['handle_to_eef_pos']],axis=2)
    df=pd.DataFrame({'hmax':h.max(1),'hfin':h[:,-1],'drop':h.max(1)-h[:,-1],'hq_fin':hq[:,-1],'hq_max':hq.max(1),
                     'q0fin':q0[:,-1],'q1fin':q1[:,-1],'dist_fin':dist[:,-1],'a7fin':A[:,-50:,7].mean(1)})
    return df.round(3)
s_tr=summ(O_tr,A_tr,'train'); s_tg=summ(O_tg,A_tg,'target')
print('TRAIN20\n',s_tr.T.to_string()); print('TARGET\n',s_tg.T.to_string())
# door fall-back: for episodes where hinge>0.05 at some point, after peak is hinge decreasing?
for nm,O in [('train100',tr['obs']),('target',O_tg)]:
    h=O[:,:,F['hinge_qpos']][:,:,0]
    drops=h.max(1)-h[:,-1]; opened=h.max(1)>0.1
    print(nm,'opened n=',opened.sum(),'mean drop among opened',drops[opened].mean().round(4),' frac with drop>0.02',(drops[opened]>0.02).mean().round(3))
    # steady hinge velocity after reaching 0.2 (door drifting?)
    hv=np.diff(h,axis=1)
    late=hv[:,-100:].mean(1)
    print('   late mean hinge velocity per step (opened eps)',late[opened].mean().round(5),'; frac eps where final hinge<0.4-0.02 among success',((h[:,-1]<0.38)&(h[:,-1]>0.3)).sum(),'of',(h[:,-1]>0.3).sum())
# distribution of final hinge among successes
for nm,O in [('train100',tr['obs']),('target',O_tg)]:
    hf=O[:,-1,F['hinge_qpos']][:,0]; print(nm,'final hinge quantiles of successes',np.quantile(hf[hf>0.3],[0,0.1,0.25,0.5,0.75,1]).round(3))
```