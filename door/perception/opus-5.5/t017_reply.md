HYPOTHESIS: The constant +1 cm world-x offset of the target's handle_pos sensor is the main cause. It shifts the approach x set point (collision stall: target eps 5, 7, 9, 11, 19) and also the turning-phase posture (target ep 12 turned the handle only slowly, to 0.41 rad, while the policy held an observed x error of 0.028 that was really about 0.013–0.018). The 3 mm white noise is a minor secondary perturbation.

The training failures split into two modes. Two are x-clearance stalls with the gripper never opening (ep 9 x36 = 0.009, ep 56 x36 = 0.014). Four are partial-turn failures in which the gripper opened but the handle stopped at 0.16–0.78 rad (eps 11, 34, 49, 78). Target ep 12 is the second mode, and its sensor-observed x error sat 1 cm high throughout the turn. So the bias also degrades the turning phase, which Fix A corrects at the same time. Next I'll do a clean offline check of Fix A on matched early states (t=0–15, where target and training true states are nearly identical). The edited policy on target observations should reproduce the original policy's training actions, apart from the noise. I'll compare the error against the unedited policy. I'll also check from the data how the gripper responds to a[7] (proportional or sign-based), since sign-based accumulation would make the gripper sensitive to noise when a[7] is near 0.

```python
# (b) matched-state check: early steps where true states nearly coincide
def mae(a,b): return np.abs(a-b).mean(0)
ts=slice(0,16)
d_orig=[];d_A=[];sdiff=[]
for i in range(20):
    sdiff.append(np.abs(o_tg[i,ts,14:21]-o_tr[i,ts,14:21]).max())
    d_orig.append(mae(policy_act(W,o_tg[i,ts]), tr['actions'][i,ts]))
    d_A.append(mae(policy_act(WA,o_tg[i,ts]), tr['actions'][i,ts]))
print('max joint diff matched t<16: %.4f rad'%max(sdiff))
print('mean|a_orig(tg)-a(tr)|', np.mean(d_orig,0).round(3), np.mean(d_orig).round(4))
print('mean|a_A(tg)-a(tr)|   ', np.mean(d_A,0).round(3), np.mean(d_A).round(4))
# signed mean diff (systematic part) for the most affected outputs
so=np.mean([ (policy_act(W,o_tg[i,ts])-tr['actions'][i,ts]).mean(0) for i in range(20)],0)
sa=np.mean([ (policy_act(WA,o_tg[i,ts])-tr['actions'][i,ts]).mean(0) for i in range(20)],0)
print('signed mean diff orig', so.round(3), '\nsigned mean diff A   ', sa.round(3))
# gripper model: dg vs a7
g=o_tr[:,:,60]; dg=np.diff(g,axis=1).ravel(); a7=tr['actions'][:,:-1,7].ravel()
for lo,hi in [(-1,-0.5),(-0.5,-0.1),(-0.1,0),(0,0.1),(0.1,0.5),(0.5,1.01)]:
    m=(a7>=lo)&(a7<hi); print('a7 in [%.1f,%.1f): mean dg %.5f  n=%d'%(lo,hi,dg[m].mean(),m.sum()))
```