HYPOTHESIS: A 3-step (150 ms) action delay plus a 1.22 times stronger arm response destabilise the policy's feedback loop (a limit cycle near 1.3 Hz). A proper predictor barely helps (radius 1.16 to 1.03 only when combined with s = 0.45, the same as plain scaling); the main cure is to reduce the arm gain. The same delay acts on the gripper channel as well.

The free-response numbers are consistent: T = 0.049 and v-retention 0.056. The predictor with these values and s = 1 still has radius 1.155 in hold, plain scaling at the same s gives 1.191, and at s = 0.45 both give 1.03. So the predictor adds almost nothing, and I drop it in favour of output gain reduction on the arm rows (physically, s must include the 1/1.22 gain correction). Before choosing s, I need to see why the failing episodes drop the cube, because the grasp hold is the part most exposed to delay in a7. I will print a fine-grained window around the first loss of grasp in failing target episodes (per-step a7, opening, cube z, gripper-to-cube), and look at how a7 behaves in the hold phase.

```python
fails=[e for e in range(20) if not tg['success'][e]]
print('failing seeds',[idx[e] for e in fails])
def window(e,t0,t1,step=2):
    o=tg['obs'][e];a=tg['actions'][e];gg=o[:,56]-o[:,57]
    for t in range(t0,t1,step):
        print(t,'gtc',np.round(o[t,7:10],3),'cz',round(float(o[t,2]),3),'open',round(float(gg[t]),3),'a7',round(float(a[t,7]),2),'a7(t-3)',round(float(a[max(t-3,0),7]),2),'eefz',round(float(o[t,47]),3),'|v|',round(float(np.abs(o[t,31:38]).mean()),2))
e=idx.index(6); s=idx[e]; print('seed 6 around lift and loss (lifted steps 53)'); 
is_l=tg['is_success'][e].astype(bool); tl=np.where(is_l)[0]; print('lifted at',tl[:5],'...',tl[-5:])
window(e,max(tl[0]-4,0),tl[0]+70,4)
# hold-phase a7 mean in successes vs failures (target), per stage when cube lifted
for lab,eps in (('succ',[e for e in range(20) if tg['success'][e]]),('fail',fails)):
    hold=[]; 
    for e in eps:
        m=tg['is_success'][e].astype(bool)[:499]; hold.append(tg['actions'][e][:499,7][m])
    h=np.concatenate(hold) if hold else np.array([0]); print(lab,'a7 while lifted: mean',h.mean().round(3),'frac<0',(h<0).mean().round(3))
mt=tr['is_success'][idx][:,:499].astype(bool); ht=tr['actions'][idx][:,:499,7][mt]; print('train a7 while lifted: mean',ht.mean().round(3),'frac<0',(ht<0).mean().round(3))
```