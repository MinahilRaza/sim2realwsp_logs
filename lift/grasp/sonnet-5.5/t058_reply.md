HYPOTHESIS: the target changes the cube-finger or cube-table contact. In the target the cube ends up held clearly off-centre between the fingers, with |f₊ + f₋| of about 3.4 mm on average in the target vs 1.3 mm in train for the same episodes (for example ep 14: −6.3 mm vs −0.75 mm, ep 3: +11.2 vs −2.0). Equal finger forces would normally centre the cube, so this suggests the cube is not being pushed into the centre by the first finger. That means higher cube–table resistance (friction or mass) or a deadband in the finger joints. It also fits the weaker, higher grasps.

To see how the asymmetry forms, I'll look at the time course after closing onset for matched episodes. For each pair I'll print f₊, f₋ and their sum (the cube offset) at several steps after the contact, in train and target, together with the cube position in the gripper frame.

```python
def asym_trace(e, ks=(0,2,4,6,8,10,14,20,30,50,80)):
    t = int(ci_tr.t_close[e]); t2 = int(ci_tg.t_close[e])
    out={}
    for nm_,O,tt in (('tr',TR_O,t),('tg',TG_O,t2)):
        o = O[e, tt:tt+90]
        out[nm_] = {k: (round(o[k,56]*1000,1), round(o[k,57]*1000,1), round((o[k,56]+o[k,57])*1000,1), round(o[k,8]*100,2), round(o[k,2],3)) for k in ks if k<len(o)}
    return out
for e in [14, 2, 3, 4]:
    r = asym_trace(e)
    print('=== ep', e, ' t_close', int(ci_tr.t_close[e]), int(ci_tg.t_close[e]), ' (f+, f-, f+ + f-, gy cm, cube z)')
    for k in r['tr']:
        print(' k=%2d TR'%k, r['tr'][k], ' | TG', r['tg'].get(k))
```