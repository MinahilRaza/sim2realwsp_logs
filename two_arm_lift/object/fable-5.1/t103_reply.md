HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

In the hold phase both candidates leave the policy essentially intact (mean |da| 0.029 vs 0.033, per-component bias ≤ 0.03, i.e. ≤1.5 mrad of joint target per step — far below the policy's own closed-loop corrections); the extra cost of candidate 3 is confined to the approach (states with some |da| > 0.2: 17% → 27%, still ~0.01 rad target error on single steps, below the initial joint noise). Before deciding I want to identify the one target stall onset that candidate 3 does not cover and why (gripper opening at that onset), and check per stall onset how many steps of the burst each candidate is on — if the lost case is a genuinely open-gripper stall I would reconsider the threshold.

```python
rows=[]
for _,rw in dtg.iterrows():
    if rw.t0==0: continue
    e=int(np.where(tg['seed']==rw.seed)[0][0]); r=int(rw.arm); t0=int(rw.t0); b=int(rw.burst)
    ga=(g0_tg if r==0 else g1_tg)[e]; gb=(g0_tg3 if r==0 else g1_tg3)[e]; col=65 if r==0 else 115
    rows.append((int(rw.seed), r, t0, b, int((ga[t0:t0+b]>0).sum()), int((gb[t0:t0+b]>0).sum()), round(float(O_tg[e,t0,col]),4), round(float(O_tg[e,t0:t0+b,col].min()),4), round(float(gb[t0]),2)))
print(pd.DataFrame(rows, columns=['seed','arm','t0','burst','on_c2','on_c3','gq_t0','gq_min_burst','gate3_t0']).to_string())
```