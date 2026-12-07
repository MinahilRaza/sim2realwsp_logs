HYPOTHESIS: The 3-step action delay (with kp about 37.5 instead of 50) pushes the lateral joint group (0,2,4,6) into a slow limit cycle. This accounts for most of the early gripper closing in height, but not most of the off-centre closing, so a second effect (slower or mistimed in-plane descent, or x offset) is still open.

One correction on bookkeeping: the block I called run 9 last time was never executed, so this output is the real run 9, and no numbers were lost. The causal test is only partly a confirmation. Removing the lateral wobble from the recorded target observations moves the first close from dz=−4.7 to −1.9 cm, against −0.95 cm for the train control treated the same way (about 73% of the gap). The horizontal offset falls only from 4.3 to 3.3 cm, against 1.2 cm in train (about 35% of the gap), and a7 sign flips per step in reach drop from 0.040 to 0.010. I also had to revise the anticipation idea: in-plane lead with τ=0.15 at full in-plane gain gives rho90 of 1.06 (near) and 1.107 (grasped), so it needs g_inp≈0.7 (1.000 and 1.016), and the plain lateral scale alone gives 1.000–1.002. The wobble removal cannot touch x, so I will now split the offset into x and y, compare the mean path and the forward and downward speeds of target and train over the first 100 steps, and check the time at which the gripper trigger and joint-1 reversal occur relative to the path. If the x offset dominates, in-plane tracking or timing is the second cause; if y dominates, the path itself is displaced by the wobble.

```python
def path_stats(O,A,nm):
    print(nm)
    for t in [20,40,60,80,90,100]:
        o=O[:,t]; g=o[:,F['gripper_to_cube_pos']]
        print('  t%3d eef x %.4f y %.4f z %.4f | g2c x %.4f (|x| %.4f) |y| %.4f dz %.4f | v_eef x %.4f z %.4f m/s | a1 %.2f a3 %.2f | fw %.4f'%(t,o[:,45].mean(),o[:,46].mean(),o[:,47].mean(),g[:,0].mean(),np.abs(g[:,0]).mean(),np.abs(g[:,1]).mean(),g[:,2].mean(),
            (O[:,t,45]-O[:,t-4,45]).mean()/0.2,(O[:,t,47]-O[:,t-4,47]).mean()/0.2,A[:,t,1].mean(),A[:,t,3].mean(),(o[:,56]-o[:,57]).mean()))
path_stats(OTa[idx],ATa[idx],'train matched'); path_stats(OGa,AGa,'target')
# first close, split into x and y, raw vs smoothed-lateral (target)
def ev_xy(O,a7):
    r=[]
    for e in range(len(O)):
        s=a7[e]>0; t=next((t for t in range(40,T0-5) if s[t:t+3].all()),None)
        if t is None: continue
        g=O[e,t,F['gripper_to_cube_pos']]; r.append((t,g[0],g[1],g[2]))
    return np.array(r)
SG=np.array([wobble_free(OGa[e,:T0]) for e in range(20)])
for nm,O in [('target raw',OGa[:,:T0]),('target smoothed',SG),('train matched',OTa[idx][:,:T0])]:
    r=ev_xy(O,a7_of(O)); print(nm,'first close: t %.0f  g2c x %.4f (sd %.4f) y %.4f (sd %.4f)  |x| %.4f |y| %.4f dz %.4f'%(np.median(r[:,0]),r[:,1].mean(),r[:,1].std(),r[:,2].mean(),r[:,2].std(),np.abs(r[:,1]).mean(),np.abs(r[:,2]).mean(),np.median(r[:,3])))
# recorded gripper opening vs a7 history: does the gripper follow a7 delayed by 3 with an integrator? find lag by correlation of d(fw) and sign(a7)
for nm,O,A,kset in [('train',OTa,ATa,range(0,6)),('target',OGa,AGa,range(0,9))]:
    fw_=O[:,:,56]-O[:,:,57]; dfw=np.diff(fw_,axis=1); s=np.sign(A[:,:,7])
    cc=[np.corrcoef(dfw[:,12:300].ravel(),s[:,12-k:300-k].ravel())[0,1] for k in kset]
    print(nm,'corr d(fw) vs sign(a7_{t-k}), k=',list(kset),np.round(cc,2))
# in-plane reversal timing: when does a1 turn negative for 3 steps after first close, relative to first close
def rev(O,A):
    out=[]
    for e in range(len(O)):
        s=A[e,:,7]>0; t=next((t for t in range(40,300) if s[t:t+3].all()),None)
        if t is None: continue
        u=A[e,:,1]<0; t2=next((k for k in range(t,t+60) if u[k:k+3].all()),None); out.append(np.nan if t2 is None else t2-t)
    return np.array(out,float)
print('a1 reversal delay after first close: train matched median',np.nanmedian(rev(OTa[idx],ATa[idx])),'target',np.nanmedian(rev(OGa,AGa)))
```