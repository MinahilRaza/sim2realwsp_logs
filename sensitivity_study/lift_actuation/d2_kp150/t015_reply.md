HYPOTHESIS: The 2-step action delay plus the 1.2-1.4x stronger arm response turn the policy's high-gain arm feedback into a limit cycle of about 7 steps that shakes the hand during approach and while the cube is held. The full-S predictor edit is the candidate, if it is also stable in the grasp and hold phases.

Run 14 decides the comparison by the rules I set beforehand. Diagonal S fixes joint 3 (0.23 to 0.16, mean a3 0.66 against an intended 0.69) but raises joints 5 and 6, so total reach error goes from 0.144 to 0.171 and it loses.

The gain-only edits are the different approach, and none beats the predictor:
- **rho:** still unstable (radius 1.209/1.077).
- **0.5 rho:** 17% of train states stay above 1.
- **0.25 rho:** stable, but reach error is 0.272 with joint 1 at 0.49 of its command, so the approach would be slow.

Counting the original, I've put 13 weight sets through these offline tables (5 in run 9, 3 more in run 10, 4 more in run 14). The constants in the final one come from the plant, but its form was chosen after seeing scores, so the offline numbers are somewhat optimistic for it.

One gap has to close before I finish: every radius so far used states at t=12-60, the reach only. The drops happen at t=106-495, and I have never checked stability in the grasp, lift and hold phases. The Kinematic Jacobian was also fitted on t=5-80. I now check the saved weights there on all 20 target episodes and 100 training episodes, with the Jacobian refitted on t=80-400, and report the worst episodes instead of only medians. If a substantial fraction of hold states is above 1, the edit isn't finished.

```python
sv={k:np.asarray(current_weights()[k],float) for k in NAMES}
print('saved edit equals build2 full-S (float32): max diff', max(np.abs(sv[k]-base2[k]).max() for k in NAMES), '| W1,b1 untouched:', np.array_equal(sv['W1'],W['W1']) and np.array_equal(sv['b1'],W['b1']))
Jk_reach=Jk.copy(); Jk_late,r2l=kinJ(80,400); print('kinematic Jacobian R2, t80-400:',np.round(r2l,2),' relative change vs t5-80: %.2f'%(np.linalg.norm(Jk_late-Jk_reach)/np.linalg.norm(Jk_reach)))
phases={'grasp t70-110':(70,110),'lift t110-160':(110,160),'hold t160-480':(160,480)}
def evalp(tag,N,J,P=P_tg,d=2):
    global W,Jk
    W=N; Jk=J
    for pn,(lo,hi) in phases.items():
        for nm,o in (('train',tro),('target',tgo)):
            rg=np.random.default_rng(1); nE=o.shape[0]; R=np.zeros((nE,3))
            for i in range(nE):
                for k,t in enumerate(rg.integers(lo,hi,3)): R[i,k]=spec(o[i,t],P,d)[0]
            print('%-10s %-14s %-6s osc median %.3f p90 %.3f max %.3f frac states>1 %.2f | episodes with mean>1: %d of %d'%(tag,pn,nm,np.median(R),np.quantile(R,.9),R.max(),(R>1).mean(),(R.mean(1)>1).sum(),nE))
    W=Wsave; Jk=Jk_reach
evalp('original',Wsave,Jk_late); evalp('saved',sv,Jk_late)
print('-- saved edit, delay 3 and train plant delay 0, late Jacobian'); evalp('saved d3',sv,Jk_late,P_tg,3); evalp('saved d0tr',sv,Jk_late,P_tr,0)
# edited versus original action size in the held phase on target observations: does it still hold the cube (gripper closed), small joint commands
for nm,o in (('train',tro),('target',tgo)):
    H=o[:,150:480,2]>0.845; aE=np.clip(policy_forward(sv,o.reshape(-1,60))[5].reshape(o.shape[0],500,8),-1,1)[:,150:480]; aO=np.clip(policy_forward(Wsave,o.reshape(-1,60))[5].reshape(o.shape[0],500,8),-1,1)[:,150:480]
    print(nm,'held: mean |a joints| orig %.3f edited %.3f | per-step |da| orig %.3f edited %.3f | a7 mean orig %.2f edited %.2f | frac a7<0 orig %.2f edited %.2f | n held steps %d'%(np.abs(aO[H][:,:7]).mean(),np.abs(aE[H][:,:7]).mean(),np.abs(np.diff(aO[:,:,:7],axis=1))[H[:,1:]].mean(),np.abs(np.diff(aE[:,:,:7],axis=1))[H[:,1:]].mean(),aO[H][:,7].mean(),aE[H][:,7].mean(),(aO[H][:,7]<0).mean(),(aE[H][:,7]<0).mean(),H.sum()))
open('/work/notes.md','a').write('\n- Run 14 verdict: full-S predictor kept. diag-S reach err 0.171 vs 0.144; gain-only rho unstable, 0.5rho 17% states>1, 0.25rho reach err 0.272. 13 weight sets scored offline (incl. original), form chosen after seeing scores. Run 15 checks grasp/lift/hold stability (previously only t12-60).\n')
```