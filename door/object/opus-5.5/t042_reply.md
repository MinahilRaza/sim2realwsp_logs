HYPOTHESIS: In the target environment the handle cannot be turned past about 0.9 rad. Typical maximum handle angles are 0.8-1.0 rad, against 1.57 in training. The cause is unknown: a stiffer handle, weaker or slipping grasp, or a different handle geometry.

The matched episodes start from identical observations, so the initial states agree. The policy reaches the handle in both environments, getting within 1.5-2.4 cm in the target versus about 1 cm in training. Turning then stalls at about 0.9 rad, and the door almost never unlatches; success is 2/20 in the target versus 94% in training. Next I will compare, over time, what the policy does during the turning phase in both environments. That means handle angle, finger positions, gripper command, distance to handle, and the arm actions. This should tell me whether the handle resists more (the policy pushes but the angle stalls), the grasp slips (the distance grows), or the policy itself stops pushing. If the actions look the same while the handle stalls, the environment's physics changed; if the actions differ before the stall, the policy is reacting to a different observation.

```python
o1, o2 = otr[m], otg
def ts(o, a, e, steps):
    rows=[]
    for t in steps:
        rows.append([t, o[e,t,hq][0], o[e,t,hg][0], np.linalg.norm(o[e,t,S('handle_to_eef_pos')]), *o[e,t,gq], a[e,t,7], *a[e,t,:7]])
    return pd.DataFrame(rows, columns=['t','hq','hinge','dist','f1','f2','grip','a0','a1','a2','a3','a4','a5','a6']).round(3)
steps=[0,20,40,60,80,100,120,150,200,250,300,400,499]
for e in [2,9]:
    print('EP',e,'TRAIN'); print(ts(o1,atr[m],e,steps).to_string(index=False))
    print('EP',e,'TARGET'); print(ts(o2,atg,e,steps).to_string(index=False))
```