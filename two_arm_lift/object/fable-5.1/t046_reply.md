HYPOTHESIS: With the pot body 1.2× larger (handles and rim 2.8 cm higher, 1.4 cm farther out), the policy's reach descends on a learned absolute height profile and lands the fingers on the handle loop ~4 cm inboard of the bar; the arm then stalls in contact and never reaches/grasps.

The Panda forward kinematics (DH parameters, base yaw ±90°, grip-site 9.5 cm beyond the flange) reproduces the recorded eef positions to 1.5 mm for both robots, so I can translate any action into the intended end-effector displacement (J·0.05·a). I now look at the stalled states in failing target episodes: the policy's intended eef motion (direction and size) versus the actual eef motion, to distinguish "blocked by contact while pushing down/outward" from "policy converged to a wrong set point". I also compute for all target and training approach states the intended vertical motion as a function of the relative handle vector, to quantify how much lower the policy descends in the target at the same horizontal offset. If the intended motion in stalled states is downward/outward and large while the actual motion is ~0, contact stall is confirmed and the fix must keep the eef higher until it is outside the bar.

```python
def jac(q, base_pos, yaw, tz=0.095, eps=1e-5):
    p0,_=fk(q,base_pos,yaw,tz); J=np.zeros((3,7))
    for k in range(7):
        q2=q.copy(); q2[k]+=eps; p,_=fk(q2,base_pos,yaw,tz); J[:,k]=(p-p0)/eps
    return J
B0=np.array([0,-0.56,0.912]); B1=np.array([0,0.56,0.912])
def intended(o,a,e,t,which):
    if which==0: q=o[e,t,19:26]; J=jac(q,B0,np.pi/2); da=0.05*a[e,t,0:7]
    else: q=o[e,t,69:76]; J=jac(q,B1,-np.pi/2); da=0.05*a[e,t,8:15]
    return J@da
def to_frame(o,e,t,which,v):
    pot=o[e,t,0:3]; h=o[e,t,7:10] if which==0 else o[e,t,10:13]
    outv=h-pot; outv[2]=0; outv/=np.linalg.norm(outv); side=np.array([-outv[1],outv[0],0])
    return np.array([v@outv, v@side, v[2]])
for s,which in [(0,0),(3,0),(3,1),(0,1)]:
    i=int(np.where(seeds_tg==s)[0][0])
    print(f'target seed {s} arm {which}: t, intended eef motion (out,side,up) mm, actual eef motion mm, rel (out,side,up) mm')
    for t in range(10,80,6):
        v=intended(o_tg,a_tg,i,t,which); ep=o_tg[i,t,54:57] if which==0 else o_tg[i,t,104:107]; ep2=o_tg[i,t+1,54:57] if which==0 else o_tg[i,t+1,104:107]
        rel=o_tg[i,t,13:16] if which==0 else o_tg[i,t,16:19]
        print(t, (1000*to_frame(o_tg,i,t,which,v)).round(1), (1000*to_frame(o_tg,i,t,which,ep2-ep)).round(1), (1000*to_frame(o_tg,i,t,which,rel)).round(0))
```