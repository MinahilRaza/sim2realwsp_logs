HYPOTHESIS: the target environment has (1) a 2-step (100 ms) action delay and (2) a stiffer joint impedance controller (kp about 62.5 instead of 50, i.e. about 1.2x per-step velocity and about 1.13x steady speed), so the policy's closed loop overshoots or oscillates where it needs precision.

With a(t-2) the target one-step model fits to about 3e-4 to 2e-3 rad/s rms on all joints. The own-action gain is 1.2x (0.1055 vs 0.0872) and the velocity decay is lower (0.398 vs 0.440). For a critically damped controller with target = q + 0.05a, v(50 ms) = 0.05·kp·dt·exp(-sqrt(kp)·dt). kp=50 gives 0.0878 (observed 0.0878), and kp=62.5 predicts a velocity ratio of 1.199 and an acceleration ratio of 1.122 (observed 1.201 and 1.122–1.124), so this second change is well pinned down. Now I need to see where episodes fail: the time course of the cube, distance, gripper and grasp, and oscillation in the actions and velocities, for target successes, target failures and matched training episodes.

```python
def summary(ob,ac,name,ids):
    for e in ids:
        o=ob[e];a=ac[e]
        z=o[:,2]; d=np.linalg.norm(o[:,7:10],axis=1); g=o[:,56]-o[:,57]
        lift=np.where(z>0.84)[0]; 
        mv=np.where(np.linalg.norm(o[:,:2]-o[0,:2],axis=1)>0.01)[0]
        print(name,e,'| first d<3cm',(np.where(d<.03)[0][:1]),'first close cmd',(np.where(a[30:,7]>0)[0][:1]+30),'first lift',lift[:1],'n lifted',len(lift),'last lift',lift[-1:],'zmax %.3f zfin %.3f'%(z.max(),z[-1]),'cube moved>1cm',mv[:1],'final cube',o[-1,:3].round(3),'dfin %.3f'%d[-1],'grip fin %.3f'%g[-1])
print('TARGET success'); summary(T,At,'s',np.where(ta['success']==1)[0])
print('TARGET failure'); summary(T,At,'f',np.where(ta['success']==0)[0])
print('TRAIN matched'); summary(O,Aa,'m',range(20))
print('abs vel mean per joint, t 0-60: train',np.abs(O[:,:60,31:38]).mean((0,1)),'tgt',np.abs(T[:,:60,31:38]).mean((0,1)))
def osc(a): return np.abs(np.diff(a,axis=1)).mean((0,1))
for t0,t1 in [(0,30),(30,60),(60,100),(100,200),(200,500)]:
    print(t0,t1,'action change/step train',osc(Aa[:,t0:t1]),'\n        tgt',osc(At[:,t0:t1]))
```