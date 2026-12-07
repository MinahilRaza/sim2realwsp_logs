HYPOTHESIS: The 2-step delay plus the 1.2-1.4x stronger arm turn the policy's high-gain arm loops into a limit cycle of about 7 steps. The hand shakes at about 4.7 mm/step while holding the cube, which loosens grasps and spoils approach; delayed gripper chatter contributes less.

At the 11 target drop events (7 of 20 episodes) the mean hand speed is 4.0-5.1 mm/step. In the 16 training drops it is 0.1-2.5. The target a7 is closed on average before drops, with open streaks of only 1-5 steps, so drops mostly follow hand motion and not a commanded release. Drops in ep 13 and 17 carry 33-57% open commands, though, so the gripper isn't excluded there. With the edit, commanded-open time in held phases falls from 0.18 to 0.03, again on states visited by the original policy.

Before deciding, two weaknesses need a check. S is a full matrix built from averaged gains. Joint 1's raw output is about 2.4 and clipped, so off-diagonal terms would feed its unclipped excess into other joints, which could explain the joint 3 and 5 reach errors. I have also not compared against a fundamentally different fix.

This run builds a diagonal-S version, plus gain-only edits (rows 0-6 scaled by rho, 0.5 rho, 0.25 rho) as the different approach, and puts all of them through one table: full spectrum, t+2 action error per phase, and joint errors in the reach. The diagonal version wins only if reach error falls without losing stability. If gain-only reaches a radius below 1 while keeping its action errors near the best ones, the predictor form is unnecessary. I will report all five, including the ones that lose.

```python
Kd=np.diag(Kbar.diagonal()); Kqd=np.diag(Kqbar.diagonal())
S_full=rho*np.linalg.inv(np.eye(7)-(1-av_p)*Kbar*G_tr-rho*Kqbar*pend); S_diag=rho*np.linalg.inv(np.eye(7)-(1-av_p)*Kd*G_tr-rho*Kqd*pend)
np.set_printoptions(linewidth=200,suppress=True,precision=3)
print('S_full\n',S_full,'\nS_diag',S_diag.diagonal()); print('off-diag leak from joint 1 & 3 (mean |raw| 2.4, 1.3): col1*2.4',np.round(S_full[:,1]*2.4,2),' col3*1.3',np.round(S_full[:,3]*1.3,2))
base2=build2(); dg={k:base2[k].copy() for k in NAMES}; dg['W2'][:7]=S_diag@W['W2'][:7]; dg['b2'][:7]=S_diag@W['b2'][:7]
def gain(s):
    N={k:W[k].astype(float).copy() for k in NAMES}; N['W2'][:7]*=s; N['b2'][:7]*=s; return N
table={'original':cands['original'],'phys full-S':base2,'phys diag-S':dg,'gain-only rho':gain(rho),'gain-only 0.5 rho':gain(0.5*rho),'gain-only 0.25 rho':gain(0.25*rho)}
for nm,N in table.items():
    full(nm,N,[('target plant, delay 2',P_tg,2)])
    a=np.clip(policy_forward(N,tro.reshape(-1,60))[5].reshape(100,500,8),-1,1); o=[]
    for lo,hi in ((2,75),(75,110),(110,490)):
        r=np.clip(rho*refT[:,lo:hi,:7],-1,1); o.append(np.sqrt(((a[:,lo:hi,:7]-r)**2).mean()))
    r=np.clip(rho*refT[:,0:73,:7][:,2:],-1,1); print('   t+2 err reach %.3f grasp %.3f late %.3f | reach per joint %s | mean cmd j1 %.2f j3 %.2f | gripper sign agree grasp vs averaged %.3f | target-obs action step-change reach %.3f'%(*o,
        np.round(np.sqrt(((a[:,2:73,:7]-r)**2).mean((0,1))),2),a[:,2:75,1].mean(),a[:,2:75,3].mean(),(np.sign(a[:,75:110,7])==np.sign(refT[:,73:108,7])).mean(),np.abs(np.diff(np.clip(policy_forward(N,tgo.reshape(-1,60))[5].reshape(20,500,8),-1,1)[:,5:75,:7],axis=1)).mean()))
open('/work/notes.md','a').write('\n- Run 14: compares full-S vs diag-S (clipped joint 1/3 raw leaks through off-diagonal S) and gain-only at rho,0.5,0.25 rho as a fundamentally different fix. Drops in target happen at hand speed 4.0-5.1 mm/step vs 0.1-2.5 in train.\n')
```