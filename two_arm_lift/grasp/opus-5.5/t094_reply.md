HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. Anticipation should therefore scale with the approach speed, which turns the extra closing time into a lead distance.

Unit 238 fits the shape a speed-proportional gate needs. Near the handle with the gripper open it tracks descent speed (r = 0.64, yaw correlation only −0.22). Its median is +0.52 in fast final descents but −0.93 on the 2 cm plateau, essentially equal to its hold median of −0.96. A term calibrated to zero at the hold median is therefore about zero both in hold and on plateaus, and fires only when the grip site is descending fast. During lift (upward motion, −0.74) it gives a small positive push, which is harmless while the gripper is closed. Its one risk is far reach, where it reads high (+0.79). That is acceptable only if a7 is strongly negative there, so I check the a7 margin. I will build three candidates with the same two-median calibration as before: C1 = unit 238 alone (offset 0.5 at fast median); C2 = 202/31 at 0.2 + unit 238 at 0.35; C3 = 202/31 at 0.35 + unit 238 at 0.2, i.e. best_3 with the yaw unit swapped for the velocity unit. For each I compute late/early proxies, closure heights by yaw/hover group, target-trajectory heights, and a7 sign flips by phase. A good candidate cuts hover and plateau high closes well below best_3's 21%/12% while keeping late near best_3's 12%, with no sign flips in hold, lift or far reach.

```python
m238_fast, m238_hold = np.median(H1tr[fast,238]), np.median(H1tr[holdm,238])
def vel_term(Wbase, amp, u=238, mf=m238_fast, mh=m238_hold):
    Wn={k:v.copy() for k,v in Wbase.items()}; k=amp/(mf-mh); Wn['W2'][7,u]+=k; Wn['b2'][7]+=-k*mh; return Wn
C = {'orig':W_orig, 'best3':Wc3, 'C1 V.50':vel_term(W_orig,0.5), 'C2 A.2+V.35':vel_term(two_term(0.2,17,0),0.35), 'C3 A.35+V.2':vel_term(two_term(0.35,17,0),0.2)}
pa_or = pre_out(W_orig, obs_tr)[...,7].reshape(-1)
print('orig a7 preact: far p1/p10/p50', np.percentile(pa_or[far],[1,10,50]).round(2), '| hold p1/p5', np.percentile(pa_or[holdm],[1,5]).round(2), '| lift p1', np.percentile(pa_or[liftm],1).round(2))
pa_tg_or = pre_out(W_orig, Ot)[...,7].reshape(-1)
for nm,Wd in C.items():
    ea,la,ok,_ = per_ep(Wd); h = hz_at_close(Wd, obs_tr); htg = hz_at_close(Wd, Ot)
    pa = pre_out(Wd, obs_tr)[...,7].reshape(-1); flip = np.sign(pa)!=np.sign(pa_or)
    pt = pre_out(Wd, Ot)[...,7].reshape(-1); flt = np.mean(np.sign(pt)!=np.sign(pa_tg_or))
    s = f'{nm:12s} late {la[ok].mean():.2f} early {ea[ok].mean():.2f} | high/mid: all {np.mean(h<-0.012):.2f}/{np.mean((h>=-0.012)&(h<-0.005)):.2f}'
    for lab,msk in [('y<0',yrel<0),('y>0nh',(yrel>=0)&~hov_ep),('hov',hov_ep)]:
        s+=f' {lab} {np.mean(h[msk]<-0.012):.2f}/{np.mean((h[msk]>=-0.012)&(h[msk]<-0.005)):.2f}'
    s+=f' | tg-traj high {np.mean(htg<-0.012):.2f} ok {np.mean(htg>=-0.005):.2f} | flips far {flip[far].mean():.3f} hold {flip[holdm].mean():.4f} lift {flip[liftm].mean():.4f} all {flip.mean():.4f} tgt-all {flt:.4f}'
    print(s)
```