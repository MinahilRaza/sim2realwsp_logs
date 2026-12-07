HYPOTHESIS: The target gripper's ramp is about 3x slower. The policy's lift latch (h1 units 58 and 19 with about a dozen co-flipping units) is driven mainly by arm dynamics. It fires before the slow fingers reach the carton, because the inhibition it gets from finger closing was tuned for a gripper that closes in about 5 steps. The finger-velocity misreading (fixed by Fix A) is only part of the cause.

Run 65 shows that holding units 58 and 19 in their pre-lift state turns dz negative at most premature-lift initiations under Fix A. These are seeds 7, 8 and 9 (+3 to +6 → -9 to -11), plus 1, 5 and 12. Legitimate contact-width lifts (seeds 2, 11, 22) are unchanged. So these two units are the decisive latch handle.

Run 59 also showed that much of the existing closing-to-latch inhibition comes through one-sided h0 "closing detectors". These units move only when the fingers close, not when they open: 74, 102, 61, 25 rise on closing; 133, 78, 65, 77 fall. That allows a candidate Fix B that does not touch opening behaviour. It scales the existing connections from those detectors into units 58 and 19 by a factor m, with a b1 correction so the response with static fingers is unchanged.

First I'll measure how much of the current closing inhibition this pathway carries, and what m would be needed. Then I'll compute B's effect on dz at the initiation states. If moderate m (≤3) gives holds at the premature-lift states, with minimal change at static and opening states, B is a viable structurally different alternative to compare against A.

```python
# identify one-sided closing detectors among all h0 units (under Fix A), using initiation states
O_open=Oi.copy(); O_open[:,62]=0.0205; O_open[:,63]=-0.0205
O_st=Oi.copy(); O_st[:,62]=0; O_st[:,63]=0
O_cl=Oi.copy(); O_cl[:,62]=-0.0205; O_cl[:,63]=0.0205
hs=h0_of(Wc,O_st).mean(0); hc=h0_of(Wc,O_cl).mean(0); ho=h0_of(Wc,O_open).mean(0)
dc=hc-hs; do=ho-hs
onesided=np.where((np.abs(dc)>0.4)&(np.abs(do)<0.25*np.abs(dc)))[0]
print('one-sided closing detectors:',[(int(j),round(float(hs[j]),2),round(float(dc[j]),2),round(float(do[j]),2)) for j in onesided])
for u_,sg in [(58,1),(19,1)]:
    tot=(W1c[u_]*dc*sg).sum(); one=(W1c[u_,onesided]*dc[onesided]*sg).sum()
    inh=[(int(j),round(float(W1c[u_,j]*dc[j]*sg),2)) for j in onesided if W1c[u_,j]*dc[j]*sg<0]
    exc=[(int(j),round(float(W1c[u_,j]*dc[j]*sg),2)) for j in onesided if W1c[u_,j]*dc[j]*sg>0]
    print('unit',u_,'total closing effect',round(float(tot),2),'via one-sided',round(float(one),2),'inhib',inh,'excit',exc)
# also effect of opening on 58/19 total (for reference)
for u_ in [58,19]:
    print('unit',u_,'opening effect total',round(float((W1c[u_]*do).sum()),2))
```