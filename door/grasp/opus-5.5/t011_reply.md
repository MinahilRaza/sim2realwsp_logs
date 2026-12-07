HYPOTHESIS: The target gripper is weak and slow: finger speed is capped near 0.05 m/s and the fingers can't overcome contact forces. When the policy starts opening during the final approach (at about 5–6 cm), the fingers aren't open in time. A finger touches the handle, gets pushed shut and blocks the hand, which delays or prevents the grasp.

The actuation trace shows that finger motion follows the sign of a7, not its size: +0.02 closes at the same rate as +0.6, and -0.01 opens. The gripper is effectively a target integrated from sign(a7), and the policy dithers a7 around zero to regulate it. So gripper behaviour can only be changed by changing when a7 is positive or negative, not by scaling it. Next I'll measure the approach timing in all episodes of both environments: when opening starts, the hand-handle distance at that moment, and how open finger 1 is when the hand first reaches 4.5 cm and 3.5 cm. If target fingers are systematically less open at the same distance, and the stalled episodes are the ones with the least opening, the problem is that opening starts too late for the slower gripper. That would point to an edit making the policy start opening earlier, i.e. at a larger distance.

```python
def approach_stats(Ob,Ac,ids):
    rows=[]
    for i in ids:
        d = np.linalg.norm(Ob[i,:,h2e],axis=-1)
        q1 = Ob[i,:,60]; q2=-Ob[i,:,61]
        # opening start: first t>15 with mean sign(a7) over next 5 steps < 0 and q1<0.01
        s = np.sign(Ac[i,:,7])
        to = -1
        for t in range(15,200):
            if s[t:t+6].mean()<=-0.3 and q1[t]<0.01: to=t;break
        r=[i,to, round(d[to],3) if to>=0 else np.nan]
        for thr in [0.06,0.045,0.035]:
            tt = np.argmax(d<thr) if (d<thr).any() else -1
            r += [tt, round(q1[tt],3) if tt>=0 else np.nan, round(q2[tt],3) if tt>=0 else np.nan]
        rows.append(r)
    return pd.DataFrame(rows,columns=['ep','t_open','d_open','t60','q1@60','q2@60','t45','q1@45','q2@45','t35','q1@35','q2@35'])
print('TRAIN'); print(approach_stats(O,A,range(20)).to_string())
print('TARGET'); print(approach_stats(Ot,At,range(20)).to_string())
```