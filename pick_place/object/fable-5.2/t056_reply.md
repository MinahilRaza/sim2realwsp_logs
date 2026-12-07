HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's dive-and-close macro runs open-loop in height at a world height tuned to the tall carton, so the fingers close above or at the short carton's top and the grasp fails.

The finger readings turn out to be part of the macro. I set the closing velocity reading to ±0.12 m/s in that test, about three times the recorded median of 0.04, so the sizes are exaggerated, but the direction is clear. A closing-velocity reading multiplies the commanded descent (about -6 to -23 mm per step) and pushes the hand sideways so the carton moves from its open-finger offset toward the centre. With static open fingers the carton is held at +1.3 to +1.6 cm in the target and +1.8 to +2.1 cm in training. So the learned grasp is: approach with the carton near one finger, then sweep sideways while closing so that both fingers arrive centred. Under the gate the hand would sink with open fingers at that same approach offset and then run the unchanged close-and-sweep lower down. That puts the near finger about 2.6 cm from the carton centre, inside the 2.2-3.3 cm range seen in the recorded target successes. What I have not checked is the other horizontal direction: the dive also moves the hand forward along the fingers, so a longer open-fingered descent could carry it past the carton. I will measure, at first contact, the forward and sideways offsets of the grip site from the carton axis for successes and failures. Then I will measure the commanded forward velocity as a function of the forward offset for open, static fingers at lowered heights. A restoring zero near the success offsets means the hand waits in the right place; a steady forward drift means the gate needs to act faster or differently.

```python
def horiz_geom(o):
    """forward (along horizontal projection of gripper approach axis) and sideways (gripper y, horizontal part) offsets of the carton centre from the grip site, plus hand tilt"""
    R = Rot.from_quat(o[:, 52:56]).as_matrix(); zax = R[:,:,2]; yax = R[:,:,1]
    f = zax.copy(); f[:,2]=0; f /= np.linalg.norm(f,axis=1,keepdims=True)
    l = yax.copy(); l[:,2]=0; l /= np.linalg.norm(l,axis=1,keepdims=True)
    dvec = o[:,7:10]-o[:,49:52]
    tilt_ = np.degrees(np.arccos(np.clip(-zax[:,2],-1,1)))
    return (dvec*f).sum(1), (dvec*l).sum(1), tilt_, f
rows=[]
for name,d in (('train',tr),('target',tg)):
    for e in range(d['obs'].shape[0]):
        fm = first_move(d,e); o = d['obs'][e][fm-1:fm].astype(np.float64)
        sf, sl_, tl_, _ = horiz_geom(o)
        rows.append((name, int(d['seed'][e]), bool(d['success'][e]), fm, o[0,51]-o[0,9], sf[0], sl_[0], tl_[0], o[0,60]-o[0,61]))
G = pd.DataFrame(rows, columns=['env','seed','succ','fm','h','fwd','side','tilt','gap'])
print(G[G.env=='target'].sort_values('succ').round(3).to_string())
print(G.groupby(['env','succ'])[['h','fwd','side','tilt','gap']].agg(['mean','std']).round(3).to_string())
def fwd_field(X, W, fing, dzv):
    sf0, _, _, f = horiz_geom(X); res=[]
    for dx in (-0.02,-0.01,0.0,0.01,0.02):
        Xd,_,_ = displace(X, f*dx + np.array([0,0,dzv])); Xd = set_fingers(Xd, *fing)
        sf, _, _, f2 = horiz_geom(Xd); c = cart_cmd(Xd, raw_out(W, Xd))*1000
        res.append((sf.mean(), (c*f2).sum(1).mean(), c[:,2].mean()))
    res = np.array(res); sl, ic = np.polyfit(res[:,0], res[:,1], 1)
    return res, -ic/sl, sl/1000
for name,d in (('TARGET',tg),('TRAIN',tr)):
    X = approach_states(d, 0.07, 0.10)
    if len(X)>500: X = X[np.random.RandomState(1).choice(len(X),500,replace=False)]
    for dzv in (0.0,-0.02,-0.04):
        res, eq, sl = fwd_field(X, Worig, (0.0798, False), dzv)
        print(name, 'open static, lowered %d cm: fwd offset -> cmd fwd velocity (mm/step):'%(-dzv*100), ' '.join('%+.3f:%+5.1f'%(a,b) for a,b,_ in res), '| zero at fwd %+.2f cm, slope %.2f/step, cmd dz %.1f'%(eq*100, sl, res[:,2].mean()))
```