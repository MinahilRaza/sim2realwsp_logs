HYPOTHESIS: The target's rigid contacts expose the sloppy learned reach: the approach in x is nearly open-loop (eef tracks only ~28% of the cube's x displacement at any fixed time; the rest comes from the +x sweep continuing until the closing criterion fires) and the y feedback is weak (command gain ≈0.05 mm/step per mm), so fingers meet yawed cubes ~1 cm off-centre and either wedge on a corner or spin the cube out — tolerated in training only because fingers sank into the cube.

α(t) shows the under-reach is a gain deficit, not a transient: α_x stays at 0.27–0.29 throughout the approach and α_y only climbs to 0.72 by closing, consistent with the tiny command gains I measured (x 0.002–0.014, y 0.035–0.054 mm/step per mm). Any input-exaggeration edit interacts with the closing decision, and the earlier "premature closing" finding depended on a crude a7>0 criterion, whereas the real gripper integrates sign(a7) with a hidden ramp; I therefore need the actual gripper dynamics before judging edits that touch the approach. I will reconstruct the ramp from the data: for each training episode, align the onset of finger motion with the history of sign(a7), estimate the per-step ramp speed, and verify it predicts finger onset across episodes. If a consistent speed emerges (e.g. onset after a fixed count of net-positive sign steps), I can simulate the gripper ramp offline for any edited policy on recorded observations; if the gripper responds to a7 magnitude instead, the earlier note is wrong and the analysis of closing must change.

```python
# gripper dynamics: finger onset vs history of sign(a7)
def onset(o):  # first t where finger g0 < 0.0375 (starts closing) after t=40
    t=np.where((o[:,56]<0.0375)&(np.arange(500)>40))[0]; return t[0] if len(t) else -1
res=[]
for e in range(100):
    o=otr[e]; a=atr[e]; t_on=onset(o)
    if t_on<0: continue
    s=np.sign(a[:t_on,7]); cs=np.cumsum(s[::-1])[::-1]  # net positive steps from t to onset
    # last time a7 was negative before onset, and number of consecutive positives
    neg=np.where(s<0)[0]; last_neg=neg[-1] if len(neg) else -1
    npos=t_on-1-last_neg
    # net sum of signs over the last 30 steps before onset
    res.append([e,t_on,npos,s[-30:].sum(),s[-15:].sum(),s[-10:].sum(),(s[:40]>0).mean(),(s[40:]>0).mean()])
R=np.array(res)
print("onset t mean %.1f std %.1f; consecutive a7>0 before onset: mean %.1f min %d max %d"%(R[:,1].mean(),R[:,1].std(),R[:,2].mean(),R[:,2].min(),R[:,2].max()))
print("net sign sum last 30/15/10 steps before onset: mean %s std %s"%(np.round(R[:,3:6].mean(0),1),np.round(R[:,3:6].std(0),1)))
print("frac a7>0 early (t<40) %.2f, later %.2f"%(R[:,6].mean(),R[:,7].mean()))
# print a7 sign sequences for 3 episodes around onset
for e in [0,1,2]:
    o=otr[e]; a=atr[e]; t_on=onset(o)
    print("ep%d onset %d a7[t_on-25:t_on+6]:"%(e,t_on),np.round(a[t_on-25:t_on+6,7],1))
    print("    g0:",np.round(o[t_on-25:t_on+6,56],4))
# finger speed when closing freely (ep0 target t=150-160 fingers close into air)
o=otg[0]; print("free close finger g0 t150..162:",np.round(o[150:163,56],4)); print("a7:",np.round(atg[0,150:163,7],2))
o=otg[0]; print("open phase g0 t172..186:",np.round(o[172:187,56],4)); print("a7:",np.round(atg[0,172:187,7],2))
```