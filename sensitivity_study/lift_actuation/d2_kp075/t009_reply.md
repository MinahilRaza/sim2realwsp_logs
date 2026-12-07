HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) makes the policy's loop gain too high for the added lag. The result is a ~9-step limit cycle that wobbles the approach, mis-times the close and lift, and opens the gripper in hold.

Attenuating the acc pathway removes the training period-2 chatter but barely moves the target instability (hold p90 gets worse, 1.197 to 1.264). Adding lead on the kinematic inputs makes it clearly worse (1.11 to 1.26 in approach), so the naive anticipation edit is refuted. The unstable mode has a period of ~9 steps and comes from position feedback with too much gain for a 2-step dead time. For an integrator with 2 steps of delay plus about 1 step of lag the stable per-step loop gain is about 0.45 (non-oscillating ~0.11). The matching edit is therefore a reduction of how strongly the arm acts. I scale the arm rows 0-6 of W2 and b2 by g, which keeps the zero-action set and, except where actions saturate, the path geometry. I scan a few g values with and without acc/vel attenuation and lead, and check how often the raw arm actions saturate. The spectral radius should drop below 1 at some g.

```python
def scale_arm(W,g):
    W={k:v.copy() for k,v in W.items()}; W['W2'][:7]*=g; W['b2'][:7]*=g; return W
def show(cands):
    for nm,S_,held in [('approach',ap,False),('grasp',gr,False),('hold',ho,True)]:
        print(nm)
        for c,Wc in cands.items():
            a=scan(Wc,S_,held,37.5,2); b=scan(Wc,S_,held,50,0)
            print('  %-26s target med %.3f p90 %.3f per %.1f frac>1.005 %.2f | train med %.3f p90 %.3f'%(c,a[0],a[1],a[2],a[3],b[0],b[1]))
c2={}
for g in [1,.7,.5,.35,.25]:
    c2['g%.2f'%g]=scale_arm(Wo,g)
    c2['g%.2f acc0'%g]=scale_arm(edit_W(Wo,acc=0),g)
for g in [.5,.35]:
    c2['g%.2f tau.05'%g]=scale_arm(edit_W(Wo,tau=.05),g); c2['g%.2f tau.1'%g]=scale_arm(edit_W(Wo,tau=.1),g)
    c2['g%.2f acc0 vel0'%g]=scale_arm(edit_W(Wo,acc=0,vel=0),g)
show(c2)
for nm,S_ in [('approach',ap),('grasp',gr),('hold',ho)]:
    r=policy_forward(Wo,S_)[5][:,:7]; print(nm,'frac saturated per joint',(np.abs(r)>1).mean(0),'rms raw',np.sqrt((r**2).mean(0)))
# low-frequency (DC) loop: per-step displacement gain of the slowest controllable directions, Kq eigenvalues
for nm,S_,held in [('approach',ap,False),('hold',ho,True)]:
    E=[]
    for o in S_[:30]:
        K=pol_gain(Wo,o); D=featJ(o[10:17],held); Kq=(K@D)[:7]; Kv=K[:7,31:38]
        E.append(np.sort(np.linalg.eigvals(np.linalg.solve(np.eye(7)-.141*Kv,Kq)).real))
    print(nm,'DC loop gain eigenvalues (per rad, median)',np.median(E,0),' x0.007 per step')
```