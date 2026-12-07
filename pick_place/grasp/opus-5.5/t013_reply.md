HYPOTHESIS: The target gripper's command ramp is ~3x slower, so the fingers need ~15-20 steps to reach the carton instead of ~5. The policy's lift/carry onset is driven mainly by its arm and carton state, not by sensed finger closure, so it lifts on its training schedule and drags the open gripper through the carton.

The sweep shows that at target step 80 the carry intent (dy ≈ +60 mm/step) does not depend on gripper inputs at all: any width or velocity gives the same action. Gripper inputs only matter a few steps earlier (t=77), mostly for the descend speed. So the switch to lifting is triggered by other inputs, effectively a clock built from the arm's approach. To see what the trigger is tied to in training, I'll measure per episode the lag from close onset to lift-intent onset and from lift-intent onset to grasp onset. A tight lag from close onset with a variable grasp lag would show a fixed internal timer. Then I'll attribute the target t=77→80 switch to input groups by swapping each group back to its t=77 values.

```python
def onset_stats(O,A,P,IX,onsets,eps_idx):
    rows=[]
    for e,on in zip(eps_idx,onsets):
        dz=IX[e,:,2]*1000; dy=IX[e,:,1]*1000
        lift=None
        for t in range(on, min(on+60,497)):
            if (dz[t:t+3]>3).all() and (dy[t:t+3]>15).all(): lift=t;break
        g=P[e,on:,1]; gs = on+np.argmax(g) if g.any() else -1
        rows.append((e,on,lift,gs,(lift-on) if lift else None,(gs-on) if gs>=0 else None))
    return pd.DataFrame(rows,columns=['e','close_on','lift_on','grasp_on','lift-close','grasp-close'])
dtr=onset_stats(O_tr,A_tr,tr['phases'],IX_tr,otr_,range(100))
dtg=onset_stats(O_tg,A_tg,tg['phases'],IX_tg,otg_,range(20))
print(dtr.describe().round(1))
print('train: lift-close vs grasp-close corr', dtr[['lift-close','grasp-close']].dropna().corr().iloc[0,1].round(2))
print((dtr['lift_on']-dtr['grasp_on']).describe().round(1))
dtg['seed']=tg_seed; dtg['tg_succ']=tg['success']; print(dtg.to_string())
```