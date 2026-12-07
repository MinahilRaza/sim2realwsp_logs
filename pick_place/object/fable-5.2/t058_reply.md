HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's approach is a ballistic forward-and-down glide whose close is timed for the tall carton, so on the short carton the first close lands at the top edge and pinches or tips it unless it misses cleanly and a retry lands lower.

The dive measurement shows what the gate would cost in dynamics. In the recorded dives the hand moves about 2.7 mm down and 0.2-0.6 mm forward per step, with commands of roughly -19 mm vertical and +1 mm forward. With open, static finger readings on the same states the command becomes about -13 mm vertical and +6.5 mm forward. So an open-handed descent would be about a third slower and drift forward several times faster. Over the 4-5 cm from the close trigger to the gate threshold, that suggests the hand ends up about 1 cm past the carton axis instead of over it. That is within the spread of training successes (forward offset 0.0 ± 0.6 cm) but outside what the target successes cover (-0.5 to +0.7 cm). Before deciding whether to raise the threshold or change the gate, I need the open-fingered command field at the states the gated hand would actually pass through: lower, further forward, and moving more slowly than the recorded dive. I will construct those from recorded dive states by displacement and by scaling the joint velocity readings, and read off the forward command, vertical command and gripper command for both weight sets. If the vertical command stays clearly negative and the forward command shrinks once the hand is over the carton, the gate is workable; if the hand keeps pushing forward at any offset, the threshold or design must change.

```python
def dive_base_states(d, nback=10):
    X=[]
    for e in range(d['obs'].shape[0]):
        fm = first_move(d,e)
        if fm < 40: continue
        X.append(d['obs'][e][max(fm-nback,21):fm-1].astype(np.float64))
    return np.concatenate(X)
def field_at(X, W, h_t, fwd_t, vscale=1.0):
    sf, _, _, f = horiz_geom(X); h0 = X[:,51]-X[:,9]
    dw = f*(sf - fwd_t)[:,None]; dw[:,2] = h_t - h0
    Xd,_,err_ = displace(X, dw); Xd = open_fingers(Xd)
    Xd[:,35:42] *= vscale; Xd[:,42:49] *= vscale
    o = raw_out(W, Xd); c = cart_cmd(Xd, o)*1000; _,_,_,f2 = horiz_geom(Xd)
    return (c*f2).sum(1).mean(), c[:,2].mean(), o[:,7].mean(), (o[:,7]>0).mean(), err_
Xb = dive_base_states(tg); print('target dive base states', len(Xb), '| mean h %.3f fwd %.3f tilt %.1f'%((Xb[:,51]-Xb[:,9]).mean(), horiz_geom(Xb)[0].mean(), horiz_geom(Xb)[2].mean()))
for vs in (1.0, 0.6):
    print('joint velocity readings scaled by', vs, ' (cells: cmd fwd / cmd dz mm per step ; edited gripper raw mean, close frac | original gripper raw, close frac)')
    for h_t in (0.075, 0.06, 0.05, 0.045, 0.04, 0.035, 0.03):
        line = '  h %.3f:'%h_t
        for fwd_t in (0.015, 0.005, -0.005, -0.015):
            ff, zz, ge, ce, er = field_at(Xb, Wed, h_t, fwd_t, vs); _,_, go, co, _ = field_at(Xb, Worig, h_t, fwd_t, vs)
            line += '  fwd %+.3f: %+5.1f/%+6.1f ; %+5.2f %.2f | %+5.2f %.2f ||'%(fwd_t, ff, zz, ge, ce, go, co)
        print(line)
```