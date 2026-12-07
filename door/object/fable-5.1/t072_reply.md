HYPOTHESIS: The target handle resists turning so at contact it does not yield under the descending gripper; the fingers (~2.5 cm open at contact) land on a handle that does not move away and are blocked from opening further, the policy keeps a7 sign-neutral, so the fingers never straddle the handle (which in training lets the door-side finger hook it for the pull), and the eef is shoved toward the robot and slides off before the latch releases.

The door swings toward the robot (door_pos y increases by 0.085 m while opening in ep2), so the policy pulls the door by hooking the door-side finger behind the handle — this confirms the handle must sit between the fingers, and it explains why both the turn and the pull fail in the target when the fingers never get around the handle. The timing is tight: under H4 the fingers reach full opening at t≈44 (range 39–46) while first contact happens at t≈35–51 depending on the episode. I now compute, per target episode, the predicted finger opening (gripper model, H4 vs original) at the exact first-contact step (first observation divergence) and at the step the eef comes within 3.5 cm, to see whether the fingers are fully open at contact in all episodes or whether an earlier opening is needed.

```python
print('ep  t_contact(first obs div)  t(d<0.035)  grip@contact actual | pred orig | pred H4 || grip@d<0.035 pred H4')
late=[]
for e in range(20):
    d=np.abs(Otr[e]-Otg[e]).max(axis=1); t0=int(np.argmax(d>1e-4)); t0=t0 if 30<=t0<=70 else int(np.argmax(D_tg[e]<0.035))
    t1=int(np.argmax(D_tg[e]<0.035))
    qo,_=predict_grip(W,Otg,Atg,e,T=70); qh,_=predict_grip(WH,Otg,Atg,e,T=70)
    print(f'{e:2d}  {t0:3d}  {t1:3d}  {Otg[e,t0,60]:.3f} | {qo[t0-1]:.3f} | {qh[t0-1]:.3f} || {qh[t1-1]:.3f}')
    late.append(qh[t0-1])
print('H4 predicted grip at contact: min %.3f median %.3f ; fraction >=0.035: %.2f'%(min(late),np.median(late),np.mean(np.array(late)>=0.035)))
# how early could the fingers open? check unit 79 and the a7 under H4 at d in [0.08,0.12) for the target episodes (per-step a7 trace ep6 which has early contact)
e=6; a7o=policy_act(W,Otg[e,:50])[:,7]; a7h=policy_act(WH,Otg[e,:50])[:,7]
print('ep6: t, d, a7 orig, a7 H4, h1[79]:'); 
for t in range(24,46,2): print(t, round(float(D_tg[e,t]),3), round(float(a7o[t]),2), round(float(a7h[t]),2), round(float(H1tg[e,t,79]),2))
```