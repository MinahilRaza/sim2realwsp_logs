HYPOTHESIS: Contact between gripper and handle transmits less tangential force in the target (lower friction, i.e. a more slippery handle or fingers). At first contact the fingers slide along the lever instead of dragging it, and later the lever slips out of the grip during turning and pulling, so the handle stalls at ~1 rad and the door is never pulled open.

At the first contact step, the training handle is dragged by the fingers (hq −0.01 to −0.07 or +0.006 to +0.014 within a few steps). In the target it doesn't move at all, yet the target arm travels further: eef 9–23 mm further in −y, joint 2 up to 40 mrad further. So the arm meets less resistance, which argues against a stiffer handle and for weaker tangential contact forces. This also explains three earlier observations: the target handle never goes negative, in-distribution pressing-induced turning is unchanged, and the slip is followed by fingers closing on nothing. Before designing an edit I need to know how the gripper action works. If a7 sets the finger target directly, finger position should follow the current a7; if a7 is integrated (as in older robosuite: target += 0.01·sign(a7)), it should follow the cumulative sum. I'll compare both relations on pre-contact steps.

```python
# gripper model check on free-space steps (before first contact) across all train episodes
G=[];Acur=[];Acum=[];Asgn=[]
for e in range(100):
    d=np.linalg.norm(O_tr[e,:,10:13],axis=1)
    T=60 if e>=20 else first[e]
    T=min(T,first[e]) if e<20 else T
    g=O_tr[e,:,60]-(-O_tr[e,:,61])  # finger opening sum
    cs=np.clip(np.cumsum(0.01*np.sign(A_tr[e,:,7])),-1,1)
    for t in range(3,T):
        G.append(g[t+1] if t+1<500 else g[t]); Acur.append(A_tr[e,t,7]); Acum.append(cs[t])
G=np.array(G);Acur=np.array(Acur);Acum=np.array(Acum)
print('n',len(G),'corr(g_next, a7 current) %.3f  corr(g_next, cumsum sign) %.3f'%(np.corrcoef(G,Acur)[0,1],np.corrcoef(G,Acum)[0,1]))
e=0
print('ep0 t, g(open sum), a7, cumsign')
for t in range(0,19): print(t, round(float(O_tr[e,t,60]-O_tr[e,t,61]),4), round(float(A_tr[e,t,7]),2), round(float(np.cumsum(0.01*np.sign(A_tr[e,:t+1,7]))[-1]),2))
```