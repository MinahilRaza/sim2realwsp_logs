HYPOTHESIS: The target gripper's fingers are force-limited, capped at about 0.05 m/s. Something on the handle side may also have changed, because in target episode 14 the fingers opened fully, yet the hand stalled 0.034 m from the handle and the handle turned only slowly, to 0.91 rad over 200 steps, while in training it reached 1.57 rad in 110 steps.

Episode 14 adds to the picture. The fingers opened normally (to 0.032/-0.039), but the hand never closed the last 1.5 cm to the handle as it did in training (0.021). The handle turned at about a third of the training rate and then stalled. A weak finger alone doesn't obviously explain this, so the handle mechanism may also be stiffer. It's also possible that the weak fingers yield under the pushing load, so the hand slides off the lever instead of turning it. To separate these, I'll measure handle-turning rates in all successful episodes in both environments (time from 0.2 to 1.4 rad) together with finger posture and hand distance during the turn. If successful target turns are also systematically slower, with the fingers pushed fully to one side, the weak grip during turning is the cause. If turn rates are normal whenever the grasp is normal, the problem is confined to the approach/grasp phase.

```python
def turn_stats(Ob,Ac,ids):
    rows=[]
    for i in ids:
        h=Ob[i,:,13]
        t02 = np.argmax(h>0.2) if (h>0.2).any() else -1
        t14 = np.argmax(h>1.4) if (h>1.4).any() else -1
        seg = slice(max(t02,0), t14 if t14>0 else 300)
        d = np.linalg.norm(Ob[i,seg,h2e],axis=-1).mean()
        g1 = Ob[i,seg,60].mean(); g2=Ob[i,seg,61].mean()
        aa = np.abs(Ac[i,seg,:7]).mean()
        a7 = Ac[i,seg,7].mean()
        rows.append((i,t02,t14,t14-t02 if t14>0 else -1, round(d,3), round(g1,3), round(g2,3), round(aa,2), round(a7,2)))
    return pd.DataFrame(rows, columns=['ep','t02','t14','dur','d','g1','g2','|a|','a7'])
print('TRAIN'); print(turn_stats(O,A,range(20)).to_string())
print('TARGET'); print(turn_stats(Ot,At,range(20)).to_string())
```