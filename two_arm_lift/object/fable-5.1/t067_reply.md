HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

The gate fires at the stall onset in every stuck target arm and stays silent in the arms that succeed, but two issues appeared: (1) the pot centre rises to 0.904 in some pre-grasp target states (single-arm tilt), so the 0.90 "lifted" threshold is too tight (I will raise it to 0.92; hold-phase pot z is ≥0.97); (2) in training, 45% of arm0's "straddle" states (within 2 cm of the bar, 0–2 cm above it) are stationary and would turn the gate on — if the hand pauses while straddling the bar, the gate would start a full hop and could carry the hand past the bar. I need to see what those states are: which episodes they come from, their rel_out/rel_up, whether the original policy grasped shortly after (a genuine settling pause) or stayed stuck (a stall on the training pot that the hop would actually help). That decides whether the band's upper limit must be lowered (e.g. −1.5 cm) or an additional condition is needed.

```python
_,_,_,_,h1t,_=policy_forward(Ws,Otr)
ep_idx=np.repeat(np.arange(100),500); t_idx=np.tile(np.arange(500),100)
for which,gu,rs,gc,col in [(0,G0,13,65,2),(1,G1,16,115,3)]:
    rel=Otr[:,rs:rs+3]; relf=frame_motion(Otr,rel,which)
    strad=(np.abs(relf[:,0])<0.02)&(relf[:,2]>-0.02)&(relf[:,2]<0)&(Otr[:,gc]>0.03)&(Otr[:,2]<0.90)
    son=strad&(h1t[:,gu]>0)
    eps=ep_idx[son]; ts=t_idx[son]
    # time to grasp from these states
    ttg=[]; stuck=0
    for e,t in zip(eps,ts):
        g=pf[e,col]
        if g>t: ttg.append(g-t)
        elif g<0: stuck+=1
    ttg=np.array(ttg)
    print(f'arm{which}: straddle&gate-on states {son.sum()} from {len(np.unique(eps))} episodes; grasp happened later in {len(ttg)} (median {np.median(ttg) if len(ttg) else -1:.0f} steps later, pct90 {np.percentile(ttg,90) if len(ttg) else -1:.0f}); never grasped {stuck}; already grasped-before(lost) {son.sum()-len(ttg)-stuck}')
    print('   rel_up cm pct 10/50/90:',np.percentile(100*relf[son,2],[10,50,90]).round(2),' rel_out cm:',np.percentile(100*relf[son,0],[10,50,90]).round(2),' t pct 10/50/90:',np.percentile(ts,[10,50,90]).round(0))
    cnt=pd.Series(eps).value_counts(); print('   top episodes (ep: count, succ, grasp step):',[(int(e),int(c),bool(succ_tr[e]),int(pf[e,col])) for e,c in cnt.head(8).items()])
```