HYPOTHESIS: The target gripper's command ramp is ~3x slower. The policy has a learned "keep descending while the fingers are still closing" pathway driven by gripper_qvel; with the 3x smaller closing velocity this drive is too weak, and the policy's lift/carry drive (then sustained by its own joint-velocity momentum) takes over before contact.

The swap attribution shows the lift, once started, is self-sustained through joint_vel/joint_acc, so the decisive moment is the few steps just after the close command. The earlier sweep at target seed 0, t=77 shows the gripper-velocity pathway at work there. With training-like closing speed (-0.06 m/s/finger) intended dz is about -55 to -63 mm/step (keep descending). With the target's -0.02 it is -4 to -54 mm/step depending on width (-16 at the recorded 0.07 m), and with v=0 it nearly stops. So this pathway is where the slow gripper is misread. Fix A, a physically motivated input recalibration: scale the W0 columns of gripper_qvel by the speed ratio k≈3.1 around the normalisation mean (with a b0 correction), so the policy reads finger velocity relative to the new gripper's speed. Offline check: on target steps between close onset and first carton movement, the edited policy should give more negative dz and smaller dy than the original. On states with stopped fingers (holding/carry, qvel≈0) it should barely change. A clear shift toward descend/wait during closing would support the hypothesis; no change would refute it.

```python
k=3.1
def make_qvel_scaled(k, cols=(62,63)):
    W0n=load_original('W0').copy(); b0n=load_original('b0').copy()
    for c in cols:
        col=W0n[:,c].copy()
        W0n[:,c]=k*col
        b0n += col*mean[c]*(k-1)/sd[c]
    return W0n,b0n
W0k,b0k=make_qvel_scaled(k)
WA=dict(current_weights()); WA['W0']=W0k; WA['b0']=b0k
# check: closing segments in target, from close onset to carton move
rows=[]
for e in range(20):
    on=otg_[e]; mv=summarize(O_tg,A_tg,tg['phases'],e)['move']
    for t in range(on, max(mv,on+1)):
        o=O_tg[e,t][None]
        d0,a70=intent_of(o,W); d1,a71=intent_of(o,WA)
        rows.append((tg_seed[e],t-on,W_tg[e,t],O_tg[e,t,62],d0[0,1],d1[0,1],d0[0,2],d1[0,2],a70[0],a71[0]))
dfc=pd.DataFrame(rows,columns=['seed','k','w','v','dy0','dyA','dz0','dzA','a70','a7A'])
print(dfc.groupby(pd.cut(dfc.k,[-1,3,6,9,12,16,25,60]))[['w','v','dy0','dyA','dz0','dzA','a70','a7A']].mean().round(2))
print(dfc[dfc.seed==0].round(3).to_string(index=False))
```