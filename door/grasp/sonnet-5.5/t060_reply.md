HYPOTHESIS: the stalls come from a deadlock the policy already has (hand pressed against the handle area with the gripper held open and a7 negative), which the weaker finger actuation makes more frequent; the finger-reading edit only helps when finger 0's lag is large.

The check shows two things. First, in free phases (t < 60) the edit changes training actions by under 0.02 per joint, so it is nearly a no-op where the fingers are symmetric. Second, it changes the hold phases of training (t ≥ 60: a7 shifts +0.05 to +0.25 and joints 3 and 5 move 0.06–0.15), because there the fingers are legitimately asymmetric (s ≈ 0.017). In the stalled target states it reduces the +x push only where finger 0 lags strongly (ep 5: 21→7.5 mm/step at γ=1; ep 7 and 9 reverse the push), but barely changes ep 14 (25→22), where q0 is only 5 mm short. So it is a partial fix with side effects. Before committing, I want to know whether the stalled states in the target are the same deadlock that occurs in training (episodes 9 and 11), with finger 0 behaviour as a secondary factor. I'll find all "stuck before the handle turn" episodes in both datasets (hand 3–5 cm from the handle, speed small for at least 20 steps, handle < 0.3 rad) and compare finger states, h2e and a7.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
def find_stuck(O,A,tag,tmin=50,minlen=25):
    res=[]
    for e in range(O.shape[0]):
        ep=O[e,:,F['eef_pos']].T if False else O[e][:,F['eef_pos']]
        sp=np.r_[0,np.linalg.norm(ep[1:]-ep[:-1],axis=1)]
        d=np.linalg.norm(O[e][:,F['handle_to_eef_pos']],axis=1); hq=np.abs(O[e][:,13]); hg=O[e][:,6]
        ok=(np.arange(500)>=tmin)&(d>0.028)&(d<0.05)&(sp<0.0015)&(hq<0.35)&(hg<0.05)
        # longest run
        best=0;cur=0;end=-1
        for t in range(500):
            cur=cur+1 if ok[t] else 0
            if cur>best: best=cur;end=t
        if best>=minlen:
            sl=slice(end-best+1,end+1)
            h=O[e][sl][:,F['handle_to_eef_pos']].mean(0); g=O[e][sl][:,F['gripper_qpos']].mean(0)
            res.append((e,end-best+1,best,*h,*g,A[e,sl,7].mean(),(np.sign(A[e,sl,7])>0).mean()))
    print(tag,'episodes with a stuck window (>=%d steps): %d of %d'%(minlen,len(res),O.shape[0]))
    for r in res: print('  ep %2d start %3d len %3d  h2e (%+.3f %+.3f %+.3f)  q0 %.3f q1 %+.3f  mean a7 %+.2f  frac a7>0 %.2f'%r)
    return res
rs_tr=find_stuck(tr['obs'],tr['actions'],'TRAIN100')
rs_tg=find_stuck(O_tg,A_tg,'TARGET20')
# outcome of those episodes
for tag,res,succ in [('train',rs_tr,tr['success']),('target',rs_tg,tg['success'])]:
    print(tag,'success of stuck eps:',[(r[0],int(succ[r[0]])) for r in res])
# commanded cartesian push during stuck windows
for tag,O,A,res in [('train',tr['obs'],tr['actions'],rs_tr),('target',O_tg,A_tg,rs_tg)]:
    for r in res[:8]:
        e,s0,ln=r[0],r[1],r[2]; X=O[e,s0:s0+ln]; a=policy_act(W0,X)
        print(tag,'ep',e,'cart cmd mean (mm/step)',cart_cmd(a).mean(0).round(1),' eef speed mm/step %.2f'%(1e3*np.linalg.norm(O[e,s0+1:s0+ln,F['eef_pos']]-O[e,s0:s0+ln-1,F['eef_pos']],axis=1).mean()))
```