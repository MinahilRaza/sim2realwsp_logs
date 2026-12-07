HYPOTHESIS: The target gripper's command slews about 3x more slowly. Grasp fails because the finger-velocity brake sees only a third of the trained closing speed; E1 addresses this. Release is delayed by about 10–15 extra steps, which may push some cartons past the compartment's −x edge.

E1 concentrates its changes where intended. In the target data, the largest change in intended motion is in the closing segment (0.134 cm/step, against a typical motion of 0.187), while approach, hold, release and after-release change by only 0.01–0.06. It flips the sign of a7 in only 2 of 324 target closing steps. In the training environment it changes the post-release segment noticeably (0.075 vs typical motion 0.047), because the fast training gripper's opening speed, ×3, saturates the input clip. That costs some training-env behaviour, which is reported but not scored, and I will note it. The next question is whether release still needs a fix once grasps work. If E1 makes grasps training-like, the open command should come at training-like positions. I will predict where the carton would be released in the target by replaying each training episode's own hand trajectory for the measured target delays of 15 and 20 steps after the open command. Then I count how many predicted releases fall outside the compartment (x < −0.095 or y outside [0.035, 0.28]). A rate below ~10% means the grasp fix dominates and a release edit is optional. A high rate means I need an earlier-release pathway.

```python
open('/work/notes.md','a').write("""- k=3 from peak free-closing finger speed train 0.121 vs target 0.041 m/s (run 53).
- E1 = W0[:,62:64]*3 with b0 += 2*W0[:,62:64]@(mean/sd) (exact input rescale). Closing-window intended motion target: orig (-0.035,+0.010,-0.023) -> E1 (-0.085,-0.063,-0.052); train-orig (-0.084,-0.115,-0.063) (run 54). Changes concentrated in closing (run 55); train-env post-release changed (qvel x3 saturates).
- Release delay: train +4..7 steps, target +8..22 (median ~17). Uniform b2[7] shift rejected (run 52: delays close, spurious opens).
""")
pred=[]
for e in range(100):
    t=first_open_after_carry(tr,e)
    if t is None or t>470: continue
    o=tr['obs'][e]; eef=o[:,49:52]; mp=o[:,7:10]
    off=mp[t]-eef[t]
    rel_tr=release_info(tr,e)
    row=[e,int(tr['success'][e]),mp[t,0],mp[t,1]]
    for D in [6,15,20]:
        tt=min(t+D,499); p=eef[tt]+off; row+= [p[0],p[1]]
    pred.append(row)
P=np.array(pred)
print('n',len(P),' train success among them',P[:,1].mean())
inside=lambda x,y: (x>-0.095)&(x<0.10)&(y>0.035)&(y<0.28)
for j,D in enumerate([6,15,20]):
    x=P[:,4+2*j]; y=P[:,5+2*j]; ok=inside(x,y)
    print(f"D={D}: predicted release inside compartment {ok.mean():.2f}; among train successes {ok[P[:,1]==1].mean():.2f}; x pct10/50/90 {np.round(np.percentile(x,[10,50,90]),3)} y pct10/50/90 {np.round(np.percentile(y,[10,50,90]),3)}")
print('open-command x pct', np.round(np.percentile(P[:,2],[10,50,90]),3),'y pct',np.round(np.percentile(P[:,3],[10,50,90]),3))
```