HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). The repair needs velocity damping on robot0's joints plus a joint-1 overdrive reduction with a speed governor. The relay units this requires cost about 0.038 mean action change on their own, so I want to use as few as possible.

Choosing units by measured individual cost (about 0.008 each, against a median of 0.015) brings the combined cost of 8 + 7 repurposed units to 0.038 mean absolute action change. That is barely below the 0.042 of the influence-ranked set, and robot1 is affected about as much as robot0. Fewer relays would mean less collateral change. The per-joint damping fits suggested the wrist joints 4 and 6 changed less than the others (fitted ζ about 0.98 and 1.08 in the target), and they barely move the grip-site position. I'll therefore test in the reach model whether damping only joints 0, 1, 2, 3 and 5 (plus the joint-1 governor) matches G1 with all 7 joints damped. I'll also run the one-step emulation check on training-like states, with joints 4 and 6 left undamped but scaled by 0.85 or 1.0. If the 5-joint version matches the full version within a few millimetres, I'll use it and save 4 units.

```python
def candG1sub(o, damp_joints, s_other=0.851, s1=0.5, v0=0.154, K=12.0):
    z=zfun(W0,o); a=np.clip(z,-1,1); v=o[:,40:47]; s=np.full(7,s_other); s[1]=s1
    for j in damp_joints: s[j]=0.851 if j!=1 else s1
    f=np.zeros_like(v)
    for j in damp_joints: f[:,j]=-1.93*v[:,j]
    f[:,1]+=lim(v[:,1],v0,K)
    a[:,0:7]=np.clip(s*z[:,0:7]+f,-1,1); return a
for nm,kw in [('G1 all7',dict(damp_joints=list(range(7)))),('G1 j01235, 4/6 s=.85',dict(damp_joints=[0,1,2,3,5])),('G1 j01235, 4/6 s=1',dict(damp_joints=[0,1,2,3,5],s_other=1.0))]:
    SO,SA=sim_batch_f(lambda o: candG1sub(o,**kw),O0_all,(0.525,1.05),NS); metrics2(SO,nm)
    row=[]
    for ph,(a_,b_) in phases.items():
        o=tr['obs'][:,a_:b_].reshape(-1,119).astype(np.float64); v=o[:,40:47]
        vref=AL_T*v+BE_T*np.clip(zfun(W0,o),-1,1)[:,0:7]; vc=AL_G*v+BE_G*candG1sub(o,**kw)[:,0:7]
        e=np.abs(vc-vref); row.append('%s all %.4f j4 %.4f j6 %.4f'%(ph[:5],e.mean(),e[:,4].mean(),e[:,6].mean()))
    print('    one-step tr-states:', ' | '.join(row))
```