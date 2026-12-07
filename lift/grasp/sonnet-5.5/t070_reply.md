HYPOTHESIS: failures come from the gripper command's sign chatter. Closing starts at a time set by noisy dynamic cues instead of by the geometry (premature closes at gz < −1.5 cm have only 50–80% clean grasps, vs ≥94% when gz ≥ −1.5 cm). The cube is also dropped during the hold, probably because a7 goes negative in about 25% of the hold steps. The gripper integrates the sign of a7 (closing speed is constant at −5.7 mm/step whatever its magnitude), so a streak of negative a7 steps lowers the squeeze command and the cube falls. A dropped cube then lands tilted and the policy freezes in the closed-on-nothing state.

I'll test the drop mechanism directly. I'll model the gripper command as an integrator c_t = clip(c_{t−1} + 0.2·sign(a7_t), −1, 1), which is a remembered robosuite behaviour that I'm treating as an assumption and checking against the closing-speed result. For each drop event in train and target I'll look at c and the a7 history in the 12 steps before the cube leaves, and compare with ordinary hold steps.

```python
def integ(a7, c0=-1.0, speed=0.2):
    c=np.empty(len(a7)); cur=c0
    for i,a in enumerate(a7):
        cur=np.clip(cur+speed*np.sign(a),-1,1); c[i]=cur
    return c
def drop_events(O, e):
    z=O[e,:,2]; ev=[]; lifted=False
    for t in range(len(z)):
        if z[t]>0.84: lifted=True
        elif lifted and z[t]<0.83: ev.append(t); lifted=False
    return ev
# Check integrator against finger motion: fs vs c in train ep 0 free hold
e=1; c1=integ(TR_A[e,:,7]); print('ep1 c at steps 80..110:', c1[80:110:3].round(2), ' fs:', ((TR_O[e,80:110:3,56]-TR_O[e,80:110:3,57])*1000).round(1))
rows_d=[]
for nm_,O,A,n in (('tr',TR_O,TR_A,100),('tg',TG_O,TG_A,20)):
    for e in range(n):
        c = integ(A[e,:,7])
        for t in drop_events(O,e):
            pre = A[e,t-12:t,7]
            rows_d.append((nm_,e,t,round(float(c[t-12:t].min()),2), round(float(c[t-1]),2), int((pre<0).sum()), int(max(np.diff(np.r_[0,np.where(pre>=0)[0],12])-1)), round(float(pre.mean()),2)))
dfd=pd.DataFrame(rows_d,columns=['env','ep','t_drop','c_min12','c_at_drop','n_neg12','longest_neg_streak','mean_a7_12'])
print(dfd.to_string())
# baseline: during ordinary hold (cube z>0.85 and stays) distribution of c_min over 12-step windows, and longest negative streak
cm=[]; ls=[]
for e in range(100):
    c=integ(TR_A[e,:,7]); z=TR_O[e,:,2]
    for t in range(150,488,12):
        if (z[t-12:t+12]>0.85).all():
            cm.append(c[t-12:t].min()); pre=TR_A[e,t-12:t,7]; ls.append(max(np.diff(np.r_[0,np.where(pre>=0)[0],12])-1))
cm=np.array(cm); ls=np.array(ls)
print('ordinary hold windows n=%d: c_min pcts [5,25,50] '%len(cm), np.percentile(cm,[5,25,50]).round(2), ' longest neg streak pcts [50,90,99]', np.percentile(ls,[50,90,99]))
```