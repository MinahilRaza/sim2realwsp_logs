HYPOTHESIS: Besides the lateral limit cycle, the delay gives the target arm a wrong start transient: over the first 20 steps the x position falls about 2.3 cm behind the train path. The later path does not recover this, so closing happens 2.6–4.0 cm off in x.

The x offset dominates the off-centre closing. At first close in target g2c x is 4.0 cm (sd 1.8) and y 1.3 cm; with lateral wobble removed, x is still 2.6 cm (y 0.8), while the train control is at −0.2 cm in x. The mean paths show where it comes from: at t=20 the target eef x is −0.136 versus −0.114 in train, and v_x is 0.001 versus 0.048 m/s. The gap is 2.3 cm at t=20, 2.6 at t=40, 3.0 at t=60 and 3.1 at t=80, so most of it arises before t=20. The a1 reversal comes 24.5 steps after first close in target versus 7 in train, which is consistent with closing on nothing. My earlier "wobble alone" story is therefore incomplete, and I should not rely on the lateral scale to fix the approach x. I will now look at the first 25 steps (a1, a3, a5 sequence, v, q of joints 1,3,5 in target versus train), check whether the target x lag at t=20 or t=90 separates success from failure among the 20 episodes, and evaluate the lead-edited policy on the recorded target observations in the same window to see whether it shifts the a3/a5 sign changes earlier. If success and failure do not differ in x lag, I have to look elsewhere for the failure difference.

```python
np.set_printoptions(precision=3,suppress=True,linewidth=170)
print('mean over matched seeds, joints 1,3,5: actions a1,a3,a5 and q1,q3,q5 velocity, first 25 steps')
for t in range(0,25,2):
    print('t%2d train a %s v %s x %.4f | target a %s v %s x %.4f'%(t,ATa[idx,t][:,INP].mean(0),OTa[idx,t][:,31:38][:,INP].mean(0),OTa[idx,t,45].mean(),AGa[:,t][:,INP].mean(0),OGa[:,t][:,31:38][:,INP].mean(0),OGa[:,t,45].mean()))
# all-joint mean action comparison averaged in windows
for a,b in [(0,4),(4,8),(8,12),(12,16),(16,20),(20,26)]:
    print('t%2d-%2d mean action train %s target %s'%(a,b,ATa[idx][:,a:b].mean((0,1)),AGa[:,a:b].mean((0,1))))
# x lag vs success in target
fl=OGa[:,90,45]-OTa[idx,90,45]; d20=OGa[:,20,45]-OTa[idx,20,45]
print('x lag at t=20 (target - train) per episode',d20.round(3)); print('x lag at t=90',fl.round(3))
s=tg['success'].astype(bool)
print('success eps: mean |x lag t20| %.4f t90 %.4f ; fail: %.4f %.4f'%(np.abs(d20[s]).mean(),np.abs(fl[s]).mean(),np.abs(d20[~s]).mean(),np.abs(fl[~s]).mean()))
# x-g2c and dz at first close for success / fail (raw)
def first(O,a7):
    for t in range(40,T0-5):
        if (a7[t:t+3]>0).all(): return t
    return None
r=[(tg['success'][e],)+(lambda t:(t,OGa[e,t,7],OGa[e,t,9]))(first(OGa[e],AGa[e,:,7])) if first(OGa[e],AGa[e,:,7]) is not None else (tg['success'][e],None,None,None) for e in range(20)]
R=pd.DataFrame(r,columns=['succ','t','g2cx','dz']); print(R.groupby('succ').mean().round(4).to_string())
# number of separate close attempts and grasps: count of gripper re-openings with fw<0.055 then >0.07
def attempts(e):
    fw_=OGa[e,:,56]-OGa[e,:,57]; c=0; st=False
    for x in fw_:
        if not st and x<0.056: st=True; c+=1
        elif st and x>0.07: st=False
    return c
print('close attempts per target episode:',[attempts(e) for e in range(20)],' success',tg['success'].astype(int))
```