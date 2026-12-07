HYPOTHESIS: the policy reads the task phase/gripper timing from the joint-velocity pattern; the target's 2-step action delay and ~0.72× arm speed put the velocities out of the training range, so the policy closes the gripper too high and while still laterally off-centre (median lateral error during the final descent 0.036 m vs 0.014 m in training), toppling or corner-grasping the carton.

The lateral error during the descent band is 2.6× larger in the target (0.036 vs 0.014 m; 0.017 vs 0.009 m when the hand first drops below 0.07 m), so I must determine whether this is (a) a side effect of the premature gripper activity disturbing the approach, (b) a slower lateral correction (lower gain; the policy's unsaturated lateral commands produce 0.72× motion), or (c) delay-induced oscillation. I will measure, during the approach below d_z 0.12, the zero-crossing rate and amplitude of the lateral relative position (gripper-frame x,y of milk_to_eef_pos) and the magnitude of the lateral joint commands (a0, a2, a4) in both environments. Oscillation (c) would show as more zero crossings with similar amplitude; slow correction (b) as fewer crossings with a persistent offset; and if the lateral error correlates with the gripper half-closing episodes, (a) is implicated.

```python
def lateral_dyn(o,a,pf,n):
    zc=[];amp=[];cmd=[];off=[]
    for e in range(n):
        c=first_commit(a[e]); c=c if c>0 else 200
        seg=o[e,30:c]; dz=seg[:,ep_pos][:,2]-seg[:,mp][:,2]; m=dz<0.12
        if m.sum()<8: continue
        rel=seg[m][:,m2e][:,:2]  # gripper-frame lateral offsets
        for k in range(2):
            s=rel[:,k]; zc.append(np.mean(np.sign(s[1:])!=np.sign(s[:-1]))); amp.append(np.std(s)); off.append(np.abs(s.mean()))
        cmd.append(np.abs(a[e,30:c][m][:,[0,2,4]]).mean())
    return f'zero-cross rate {np.mean(zc):.3f}, std {np.mean(amp):.4f}, |mean offset| {np.mean(off):.4f}, mean|a0,a2,a4| {np.mean(cmd):.3f}, n={len(cmd)}'
print('train :', lateral_dyn(tr['obs'],tr['actions'],tr['phase_first_step'],100))
print('target:', lateral_dyn(tg['obs'],tg['actions'],tg['phase_first_step'],20))
# correlation of lateral error with finger state during approach in the target: is the lateral error larger when fingers are partly closed?
vals=[]
for e in range(20):
    c=first_commit(tg['actions'][e]); c=c if c>0 else 200; seg=tg['obs'][e,30:c]; dz=seg[:,ep_pos][:,2]-seg[:,mp][:,2]; m=dz<0.12
    if m.sum()<8: continue
    dxy=np.linalg.norm(seg[m][:,ep_pos][:,:2]-seg[m][:,mp][:,:2],axis=1); fing=seg[m][:,gq][:,0]
    vals.append(np.corrcoef(dxy,fing)[0,1])
print('target: corr(lateral error, finger opening) per episode median', np.round(np.nanmedian(vals),2))
# how the lateral error evolves with height: median dxy in dz bins, train vs target (approach before commit)
for name,o,a,n in [('train',tr['obs'],tr['actions'],100),('target',tg['obs'],tg['actions'],20)]:
    allz=[];alld=[]
    for e in range(n):
        c=first_commit(a[e]); c=c if c>0 else 200; seg=o[e,30:c]; allz.append(seg[:,ep_pos][:,2]-seg[:,mp][:,2]); alld.append(np.linalg.norm(seg[:,ep_pos][:,:2]-seg[:,mp][:,:2],axis=1))
    allz=np.concatenate(allz); alld=np.concatenate(alld)
    print(name, 'median dxy by dz bin:', ' '.join(f'[{lo:.2f}-{hi:.2f}]:{np.median(alld[(allz>=lo)&(allz<hi)]):.3f}' for lo,hi in [(0.05,0.07),(0.07,0.09),(0.09,0.11),(0.11,0.13),(0.13,0.16),(0.16,0.2)]))
```