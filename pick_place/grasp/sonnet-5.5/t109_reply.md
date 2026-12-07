HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. Its closing→lift mode switch fires on arm cues while the slower fingers are still in transit, so it lifts and carries with open fingers and tips the carton. On release, the long opening dead time makes it let go too late along the -x sweep.

Run 107 shows that most of the target close-timing shifts come from E1, not from the gate. E1 alone shifts seeds 2, 8, 15 and 21 (by 5–18 steps); the gate alone shifts seeds 2, 9 and 15.

At the onset step itself the fingers are static, so E1 cannot change z7 there. The shift must come from the next 1–3 steps, when the recorded fingers have started moving. There, E1's larger perceived finger velocity apparently lowers z7, enough to break my "4 consecutive positive" criterion. In closed loop that matters: the close command could flip back to open as soon as the fingers move, so a slow gripper toggles instead of closing. Toggling is already seen in target failures 10 and 21. That would be a real risk of E1 for the main failure mode.

This run measures it directly. Over steps 1–10 after the first close, I count steps with z7<0 for the original and for E1 in the target, and for the original in training (the policy's natural response to fast-moving fingers). I also print the per-seed z7 sequences for the affected seeds.

E1 is safe if it adds few or no negative-z7 steps during target closing, or no more than training itself shows. If it clearly increases them, E1 risks toggling and needs reconsidering (lower k, or removing its effect on the gripper output).

```python
def neg_frac(W,d,eps,lo=1,hi=11):
    v=[];per={}
    for e in eps:
        tc=first_close(d,e)
        if tc<0: continue
        z=z7_of(W,d['obs'][e][tc+lo:tc+hi]); v.append(z<0); per[e]=z
    v=np.array(v); return v.mean(0), per
nfO,perO=neg_frac(W0o,tg,range(20)); nfE,perE=neg_frac(WE1,tg,range(20)); nfT,_=neg_frac(W0o,tr,range(100))
print("frac z7<0 at steps 1..10 after first close")
print("  TARGET orig:",np.round(nfO,2)); print("  TARGET E1  :",np.round(nfE,2)); print("  TRAIN orig :",np.round(nfT,2))
for s in [2,8,15,21,10,0]:
    e=tseeds.index(s)
    print(f"seed {s}: z7 orig {np.round(perO[e],2)}\n         E1   {np.round(perE[e],2)}  gap {np.round(gap(tg['obs'][e][first_close(tg,e)+1:first_close(tg,e)+11])*100,1)}")
```