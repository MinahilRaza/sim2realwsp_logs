HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the pull also anchors the arm while holding, so the robust fix is to rebalance the two pathways (halve the absolute pull, raise the relative gain moderately) and centre the constant bias with a finger-gated cube shift.

Free fingers respond to the magnitude of a7 (≈ −0.0028·a7 m/step of half-opening), so the extra early positive gripper commands under M0/M1 (2.7–4.1 % of approach states, mostly within 4 steps of onset but some up to 40 steps earlier) could reduce the opening before arrival — this needs quantifying per episode (integral of positive a7 well before onset). The gate also raised joint-2 saturation in approach states (2.3 %→9.6 %), which I must understand (possibly approach states with partially open fingers where the gate takes unexpected values). I will compute per-episode early positive-a7 integrals for base/M0/M1, inspect the finger-opening distribution in approach states and the gate values there, and identify the states where M1 saturates joint 2 but M0 does not.

```python
# per-episode integral of positive a7 more than 8 steps before onset
res={}
for lab,Wd in [('base',Wbase),('M0',M0),('M1',M1)]:
    S=[]
    for i,t in zip(tr.ep,tr.t):
        t=int(t); seg=otr[i,20:t-8]
        if len(seg)==0: S.append(0); continue
        a=act_w(Wd,seg)[:,7]; S.append(np.clip(a,0,None).sum())
    S=np.array(S); res[lab]=S
    print('%-5s early positive-a7 integral per episode: mean %.3f p90 %.3f max %.3f (-> half-opening loss ~%.1f mm max) ; eps with >0.5: %d' % (lab, S.mean(), np.percentile(S,90), S.max(), S.max()*2.8, (S>0.5).sum()))
# finger opening in approach states and gate values
qd_ap=(Oap[:,56]-Oap[:,57])/2; g_ap=gate(Oap)
print('approach states half-opening: p1 %.4f p10 %.4f median %.4f ; gate p1 %.2f p10 %.2f median %.2f max %.2f' % (np.percentile(qd_ap,1), np.percentile(qd_ap,10), np.median(qd_ap), np.percentile(g_ap,1), np.percentile(g_ap,10), np.median(g_ap), g_ap.max()))
# states where M1 saturates joint2 but M0 does not
A0=act_w(M0,Oap); A1_=act_w(M1,Oap); newsat=(np.abs(A1_[:,2])>0.98)&(np.abs(A0[:,2])<=0.98)
print('new j2-saturated states under M1: n=%d ; their a2 M0 mean %+.2f ; g2c_y mean %+.4f ; half-opening mean %.4f ; gate mean %.2f ; episodes %d' % (newsat.sum(), A0[newsat,2].mean(), Oap[newsat,8].mean(), qd_ap[newsat].mean(), g_ap[newsat].mean(), len(set(np.repeat(tr.ep.values, [int(t)-25 for t in tr.t])[newsat]))))
print('a2 under M0 for these states: p10 %.2f median %.2f p90 %.2f' % tuple(np.percentile(A0[newsat,2],[10,50,90])))
# how far before onset are they
tt_ap = np.concatenate([np.arange(int(t)-5-20)[::-1]+5 for t in tr.t])  # steps before onset for each Oap state
print('steps before onset of new-saturated states: p10 %d median %d p90 %d' % tuple(np.percentile(tt_ap[newsat],[10,50,90])))
```