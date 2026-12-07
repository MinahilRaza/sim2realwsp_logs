HYPOTHESIS: The target handle resists turning so at first touch it does not yield under the descending gripper; the fingers, still mostly closed at that moment, are blocked on top of the handle, the policy keeps a7 sign-neutral, so the fingers never straddle the handle (needed both to push it down and to hook it for the pull), and the eef is shoved toward the robot and slides off before the latch releases.

Under H4 the fingers are predicted fully open (≥0.035) at the moment the eef comes within 3.5 cm in 17/20 target episodes, but at the very first touch (first observation divergence, which in fast-approach episodes happens at t=30–40 with the fingers at 0.01–0.02) only in 12/20, because unit 79 only switches at d<6 cm and finger opening takes ~10 steps. Opening the fingers one phase earlier (from ~10 cm) would make the fix independent of approach speed, at the cost of perturbing the "finger clock" the network uses during the final approach. I scan h1 units for a transition at 8–10 cm that is consistent in both envs and ≈+1 again when the door is open (so that the bias compensation cancels there), and if one exists I will evaluate its effect on finger timing and on approach arm actions before deciding.

```python
b1_tr=binmean(H1tr,D_tr,Otr,0.10,0.08); b1_tg=binmean(H1tg,D_tg,Otg,0.10,0.08)
b2_tr=binmean(H1tr,D_tr,Otr,0.15,0.10); b2_tg=binmean(H1tg,D_tg,Otg,0.15,0.10)
farfar_tr=binmean(H1tr,D_tr,Otr,0.30,0.15); farfar_tg=binmean(H1tg,D_tg,Otg,0.30,0.15)
# want: far (0.15-0.3) high, drop by [0.08,0.1) in both envs, open high
sc = np.minimum(farfar_tr,farfar_tg) - np.maximum(b1_tr,b1_tg)
sc_neg = np.minimum(-farfar_tr,-farfar_tg) - np.maximum(-b1_tr,-b1_tg)
cands=np.argsort(-np.maximum(sc,sc_neg))[:12]
print('u  sgn  score | far(.15-.3) tr/tg | .10-.15 | .08-.10 | .06-.08 | near bins tr / tg | open tr/tg | w7')
for u in cands:
    sg=1 if sc[u]>=sc_neg[u] else -1
    print(f'{u:3d} {sg:+d} {max(sc[u],sc_neg[u]):.2f} | {farfar_tr[u]:+.2f}/{farfar_tg[u]:+.2f} | {b2_tr[u]:+.2f}/{b2_tg[u]:+.2f} | {b1_tr[u]:+.2f}/{b1_tg[u]:+.2f} | {mid_tr[u]:+.2f}/{mid_tg[u]:+.2f} | {near_tr[:,u].round(2)} / {near_tg[:,u].round(2)} | {open_tr[u]:+.2f}/{open_tg[u]:+.2f} | {w7[u]:+.2f}')
# also time-course of distance in training: at what t is d=0.1 typically, and how many steps from d=0.1 to d=0.035
t10=[int(np.argmax(D_tr[e]<0.10)) for e in range(100)]; t35=[int(np.argmax(D_tr[e]<0.035)) for e in range(100)]
print('train: t(d<0.10) median %d [%d-%d]; t(d<0.035) median %d [%d-%d]; steps between median %d min %d'%(np.median(t10),min(t10),max(t10),np.median(t35),min(t35),max(t35),np.median(np.array(t35)-np.array(t10)),np.min(np.array(t35)-np.array(t10))))
```