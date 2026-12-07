HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the hand arrives steeply tilted, are hit hardest.

This table exposes a real weakness of the hold-open gate for cartons near the robot. There the policy starts its close cycle 9-14 cm above the origin with the hand already over the carton (forward offset about 0), and the recorded descent is nearly vertical: about 0.07-0.11 mm forward per mm down. With open, static finger readings the forward command stays around +5 to +7 mm per step until the hand is about 2 cm past the carton. Over a 9-10 cm open-handed descent that would carry the grip site roughly 1.5 cm or more beyond the carton axis, outside the -1.1 to +1.0 cm range of training successes, and it would bring the palm onto the carton top earlier. Those near cartons are exactly the cases that succeed today, so the gate as saved could break them. The moving fingers evidently keep the dive vertical. I need to know which part of the finger reading does that: the position (partly closed) or the velocity. I will measure the forward, vertical and gripper commands on dive states placed over the carton for a grid of finger gaps and finger velocities. If a partly closed but static reading already removes the forward push, a gate that lets the fingers close to a floor gap and holds them there until the hand is low enough would keep the learned dive intact.

```python
def set_fingers2(X, gap, v):
    X = X.copy(); X[:,60] = gap/2; X[:,61] = -gap/2; X[:,62] = v; X[:,63] = -v; return X
def cmd_at(Xbase, W, h_t, fwd_t, gap, v, vs=0.85):
    sf, _, _, f = horiz_geom(Xbase); h0 = Xbase[:,51]-Xbase[:,9]
    dw = f*(sf - fwd_t)[:,None]; dw[:,2] = h_t - h0
    Xd,_,_ = displace(Xbase, dw); Xd = set_fingers2(Xd, gap, v); Xd[:,35:42] *= vs; Xd[:,42:49] *= vs
    o = raw_out(W, Xd); c = cart_cmd(Xd, o)*1000; _,_,_,f2 = horiz_geom(Xd)
    R = Rot.from_quat(Xd[:,52:56]).as_matrix(); l = R[:,:,1].copy(); l[:,2]=0; l/=np.linalg.norm(l,axis=1,keepdims=True)
    return (c*f2).sum(1).mean(), c[:,2].mean(), (c*l).sum(1).mean(), o[:,7].mean()
# base states: dive states of near-carton target episodes (tilt < 31 deg) and of far ones
near = [seeds.index(s) for s in (2,10,15,9,8,12,6,7,0)]; far = [seeds.index(s) for s in (5,11,24,37,3,35,1,4,40,39)]
def base_of(eps, nback=12):
    X=[]
    for e in eps:
        fm = first_move(tg,e); X.append(tg['obs'][e][max(fm-nback,21):fm-1].astype(np.float64))
    return np.concatenate(X)
Xnear, Xfar = base_of(near), base_of(far)
for lab_,XB in (('NEAR cartons (tilt<31)',Xnear),('FAR cartons (tilt>36)',Xfar)):
    print(lab_, 'n', len(XB), ' cells: cmd fwd / cmd dz / cmd side (mm per step) ; original gripper raw   [hand placed over the carton: fwd 0, h 0.07]')
    for gap in (0.0798, 0.074, 0.068, 0.062, 0.056, 0.050):
        line = '   gap %.4f:'%gap
        for v,vl in ((0.0,'static'),(-0.04,'closing'),(0.04,'opening')):
            ff, zz, ss, gr = cmd_at(XB, Worig, 0.07, 0.0, gap, v)
            line += '  %s %+5.1f/%+6.1f/%+5.1f ; %+5.2f |'%(vl, ff, zz, ss, gr)
        print(line)
```