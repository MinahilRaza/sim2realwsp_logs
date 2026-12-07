HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out, pot likely heavier); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier/further inboard than in training, and there the arm sticks instead of sliding onto the bar as it does in training.

At stall onset both environments show the same contact: the finger pads ~1.9 cm above the bar centre, the pads sitting on the top of loop members (bar edge / posts), the policy pushing toward the bar (−10…−50 mm/step intended) and down (−10…−35). The intended out/down ratio is similar (train recoveries 0.75, target failures 0.82), so the command is not obviously what differs. A different possibility: in training the relative motion toward the bar may come partly from the *pot* sliding toward the pushing arm (the training pot is smaller and lighter), which a heavier target pot would not do. I will decompose the recovery displacement into world-frame hand motion vs pot motion (position and yaw) during the stall→grasp interval in training recoveries, target recoveries and target failures. If training recoveries rely on pot motion and target failures show a pot that does not move, the fix should make the hand itself move (which the float does by unloading the contact); if the hand itself moves in training, the stickiness must come from friction/geometry and the float is the right lever.

```python
def disp_table(O, PH, df_, seeds_arr, lab):
    rows=[]
    for _,rw in df_.iterrows():
        e = int(np.where(seeds_arr==rw.seed)[0][0]); r=int(rw.arm); t0=int(rw.t0)
        t1 = int(rw.grasp_t) if rw.grasp_t>=0 else min(t0+60,499)
        o0=O[e,t0]; o1=O[e,t1]; Hf=handle_frame(o0,r)
        eef = F[f'robot{r}_eef_pos']; hp=F[f'handle{r}_xpos']
        d_eef = Hf@(o1[eef]-o0[eef]); d_h = Hf@(o1[hp]-o0[hp]); d_pot = Hf@(o1[0:3]-o0[0:3])
        yaw0_=Rot.from_quat(o0[3:7]).as_euler('xyz')[2]; yaw1_=Rot.from_quat(o1[3:7]).as_euler('xyz')[2]
        kind = 'fail' if rw.grasp_t<0 else ('late' if rw.n_pre>50 else 'recov')
        rows.append([lab, rw.seed, r, t0, t1, kind, *np.round(d_eef*1000,0), *np.round(d_h*1000,0), *np.round(d_pot[:2]*1000,0), round(np.degrees(yaw1_-yaw0_),1)])
    return pd.DataFrame(rows, columns=['env','seed','arm','t0','t1','kind','eef_in','eef_al','eef_up','h_in','h_al','h_up','pot_in','pot_al','dyaw'])
dd_tg = disp_table(O_tg, PH_tg, dtg, tg['seed'], 'tg'); dd_tr = disp_table(O_tr, PH_tr, dtr, tr['seed'], 'tr')
ddall = pd.concat([dd_tg, dd_tr])
print(ddall.to_string())
print(ddall.groupby(['env','kind'])[['eef_in','eef_al','eef_up','h_in','h_al','pot_in','pot_al','dyaw']].median().round(1))
```