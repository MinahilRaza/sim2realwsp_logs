HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

Candidate 1 is saved. Now I check its time course on the recorded target episodes: for each episode and arm, when the gate first fires relative to the stall onset (it should fire within a few steps after the hand stops on the structure and not before the hand is low), how often it fires in the successful target episodes (should be rare and brief), and that the pot z never approaches the 0.90 "lifted" threshold while resting (margin). I also compute the gate's state in the training straddle states (hand within ±2 cm of the bar horizontally, −2 cm < rel_up < 0, gripper open, descending) — these must remain gate-off so the final descent onto the bar is untouched.

```python
Ws=current_weights()
print('target episodes: gate first-on step per arm, number of on-steps, stall onset (first step eef speed<0.5mm/step after t=10), grasp step')
for i in range(20):
    _,_,_,_,h1i,_=policy_forward(Ws,o_tg[i]); row=[]
    for which,gu,col,c in [(0,G0,2,54),(1,G1,3,104)]:
        on=h1i[:,gu]>0; first=int(np.argmax(on)) if on.any() else -1
        sp=np.linalg.norm(o_tg[i,1:,c:c+3]-o_tg[i,:-1,c:c+3],axis=1); st=np.where(sp[10:]<0.0005)[0]; st=int(st[0]+10) if len(st) else -1
        row.append(f'arm{which}: first_on {first:3d} n_on {int(on.sum()):3d} stall_onset {st:3d} grasp {int(tg["phase_first_step"][i,col]):3d}')
    print(f'seed {seeds_tg[i]:2d} succ {int(tg["success"][i])} | '+' | '.join(row))
print('target pre-grasp max pot z:', max(o_tg[i,:max(1,int(min([s for s in tg['phase_first_step'][i,[2,3]] if s>0] or [500]))),2].max() for i in range(20)).round(4), ' train resting max pot z (t<30):', o_tr[:,:30,2].max().round(4))
# training straddle states must be gate-off
_,_,_,_,h1t,_=policy_forward(Ws,Otr)
for which,gu,rs,gc in [(0,G0,13,65),(1,G1,16,115)]:
    rel=Otr[:,rs:rs+3]; relf=frame_motion(Otr,rel,which)
    zd=Otr[:,40:47]@Jz0m if which==0 else Otr[:,90:97]@Jz1m
    strad=(np.abs(relf[:,0])<0.02)&(relf[:,2]>-0.02)&(relf[:,2]<0)&(Otr[:,gc]>0.03)&(Otr[:,2]<0.90)
    print(f'arm{which}: training straddle states n={strad.sum()}, gate on frac {np.mean(h1t[strad,gu]>0):.3f}; of those descending (zd<-0.3mm/step) {np.mean(zd[strad]<-0.006):.2f}')
```