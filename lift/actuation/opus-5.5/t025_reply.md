HYPOTHESIS: The 2-step action delay plus the halved arm stiffness slow the descent and break the policy's fast gripper feedback loop (in training the policy "ratchets" the fingers with alternating sign commands it can see immediately); in the target, isolated or early positive gripper flickers start the closure about 0.5-1 cm higher, so the cube is gripped near its top edge and held low or slips.

The onset table shows the mechanism. In training, finger motion starts on the same step as the first positive a7 (median height -1.76 cm), often followed by a "+-+-+" alternation that closes the fingers slowly while the arm keeps descending. In the target the first + takes effect 2 steps later, the policy cannot see the effect of its own command in time, the alternation pattern disappears (it becomes "+------" or "+++++++"), and finger motion starts at a median of -2.2 cm, with the first + issued at about -2.5 cm. The descent is also slower (1.6 vs 2.33 mm/step). Before choosing between a look-ahead (anticipation) fix and a gain/stiffness fix, I'll check whether, with fully open fingers, the policy's gripper output is noisier or crosses zero earlier in the target as a function of height. I'll bin a7 (mean, std, fraction positive) against height for fully open states only, in both environments. If the open-finger curves match, the early onset is set by the feedback-loop dynamics; if the target curve is shifted or noisier, the arm-state inputs (velocity, acceleration, orientation oscillations) are also contributing.

```python
def curve_open(d, eps):
    rows=[]
    for e in eps:
        o=d['obs'][e]; a=d['actions'][e]; op=o[:,56]-o[:,57]; gz=o[:,9]*100
        xy=np.linalg.norm(o[:,7:9],axis=1)
        tl=np.argmax(o[:,2]>0.84) if (o[:,2]>0.84).any() else 300
        for t in range(5,min(tl,300)):
            if xy[t]<0.04 and -6<gz[t]<1 and op[t]>0.0795:
                rows.append((round(gz[t]*2)/2, a[t,7]))
    D=pd.DataFrame(rows,columns=['gz','a7'])
    return D.groupby('gz').agg(n=('a7','size'),a7=('a7','mean'),sd=('a7','std'),pos=('a7',lambda x:(x>0).mean()))
C2=pd.concat({'train':curve_open(tr,range(100)),'train20':curve_open(tr,range(20)),'target':curve_open(tg,range(20))},axis=1)
print(C2.round(3).to_string())
```