HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. The policy's grasp logic (descend, final-close ~6 steps before reaching grasp height, carry when the arm decelerates, finger velocity as the "still closing" cue) is timed for the fast gripper, so in the target the carry starts before contact.

The sensitivity scan shows the velocity recalibration's benefit is real but limited and not monotonic in k. On the onset states, carry falls from 0.75 to 0.60 at k = 3.05 and 0.42 at 4.5, while the constructed pre-contact drift is smallest around k = 2-3. Training actions change by 0.07-0.19 on average. So fix A can't be the whole story, and I need a sharper picture of the decisive steps before designing a second component. I'll put a target failure (seed 9) side by side with its training twin over the final approach and close. For each step I'll show width, a7, hand height above the carton centre, actual hand velocity, and the original policy's intended dy/dz in each environment. That shows exactly when the two diverge and how many extra steps of waiting the target would need.

```python
def side_by_side(e, t0, t1):
    rows=[]
    for t in range(t0,t1):
        so,to=Otr[e,t],O_tg[e,t]
        rows.append((t, round(W_tr[idx[e],t],4), round(Atr[e,t,7],2), round(so[51]-so[9],3), round((Otr[e,t+1,51]-so[51])*1000,1), round(IX_tr[idx[e],t,1]*1000), round(IX_tr[idx[e],t,2]*1000), int(tr['phases'][idx[e],t,1]),
                     round(W_tg[e,t],4), round(A_tg[e,t,7],2), round(to[51]-to[9],3), round((O_tg[e,t+1,51]-to[51])*1000,1), round(IX_tg[e,t,1]*1000), round(IX_tg[e,t,2]*1000), int(tg['phases'][e,t,1]), round(to[9],3)))
    return pd.DataFrame(rows,columns=['t','TRw','TRa7','TRabove','TRvz','TRdy','TRdz','TRg','TGw','TGa7','TGabove','TGvz','TGdy','TGdz','TGg','TGmilkz'])
e=int(np.where(tg_seed==9)[0][0]); print(side_by_side(e,55,90).to_string(index=False))
```