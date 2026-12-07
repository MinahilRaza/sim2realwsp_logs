HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. The anticipation needs a gate that fires on approach to the grasp pose, not on the 2 cm plateau or in hold.

Open-gripper dwells at handle height are rare (29 states, 13 episodes), because the trained policy normally closes during the final descent. So the remaining lateness under C1 comes from moderate-speed final descents that unit 238 under-weights, not from dwells. The search turned up unit 0, which has the profile I wanted. Relative to its hold value it is high at the grasp pose with the gripper open (ratio 1), 0.69 in fast descents, about 0 on the plateau (0.04), slightly negative in far reach (−0.14, harmless since it opens more), and positive in lift (harmless while closed). Its yaw correlation is only 0.1. I will calibrate it like the earlier terms: offset 0.5 at the median pre-onset approach state (matching the 6-7-step physics lead) and 0 at the hold median. I will test D1 = unit 0 alone, D2 = unit 0 at 0.3 + unit 238 at 0.2, and D3 = unit 0 at 0.35 + 202/31 at 0.15. Besides the earlier metrics I add a retry check: after closing on nothing, the original policy must still be able to re-open. A good gate should come in at or below the original's high-close rate in hover and keep late at or below about 15%.

```python
Hact = policy_forward(W_orig, act_states)[4]
def unit_term(Wbase, u, amp, m_on=None, mh=None):
    Wn={k:v.copy() for k,v in Wbase.items()}
    m_on = np.median(Hact[:,u]) if m_on is None else m_on; mh = np.median(H1tr[holdm,u]) if mh is None else mh
    k=amp/(m_on-mh); Wn['W2'][7,u]+=k; Wn['b2'][7]+=-k*mh; return Wn
print('unit0 act-median', np.median(Hact[:,0]).round(2), 'hold', np.median(H1tr[holdm,0]).round(2), '| unit238 act', np.median(Hact[:,238]).round(2))
retry = (gap_all<0.02)&(~Ptr.reshape(-1,6)[:,2])&(d0_all>0.02)&(tt>20)
print('retry states', retry.sum(), ' orig a7<0 share there', np.mean(pa_or[retry]<0).round(2))
C2_ = {'orig':W_orig,'best3':Wc3,'C1 V.50':C['C1 V.50'],
       'D1 U0.5':unit_term(W_orig,0,0.5), 'D2 U0.3+V.2':unit_term(vel_term(W_orig,0.2),0,0.3), 'D3 U.35+A.15':unit_term(two_term(0.15,17,0),0,0.35)}
for nm,Wd in C2_.items():
    ea,la,ok,_ = per_ep(Wd); h = hz_at_close(Wd, obs_tr); htg = hz_at_close(Wd, Ot)
    pa = pre_out(Wd, obs_tr)[...,7].reshape(-1); flip = np.sign(pa)!=np.sign(pa_or)
    s = f'{nm:12s} late {la[ok].mean():.2f} early {ea[ok].mean():.2f} | high/mid all {np.mean(h<-0.012):.2f}/{np.mean((h>=-0.012)&(h<-0.005)):.2f}'
    for lab,msk in [('y<0',yrel<0),('y>0nh',(yrel>=0)&~hov_ep),('hov',hov_ep)]:
        s+=f' {lab} {np.mean(h[msk]<-0.012):.2f}/{np.mean((h[msk]>=-0.012)&(h[msk]<-0.005)):.2f}'
    s+=f' | tg high {np.mean(htg<-0.012):.2f} ok {np.mean(htg>=-0.005):.2f} | flips far {flip[far].mean():.3f} hold {flip[holdm].mean():.4f} retry->close {np.mean((pa_or[retry]<0)&(pa[retry]>0)):.3f}'
    print(s)
```