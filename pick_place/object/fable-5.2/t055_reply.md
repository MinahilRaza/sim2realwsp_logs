HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's dive-and-close macro runs open-loop in height at a world height tuned to the tall carton, so the fingers close above or at the short carton's top and the grasp fails.

The lateral field is clear and it is a real concern for the current gate. With open-finger readings the policy servoes the carton to an offset of about +1.3 to +1.8 cm along the closing axis in the target (+1.9 to +2.3 cm in training), with a restoring slope of roughly 1 mm of commanded motion per mm of offset. In the recorded target successes the carton was centred at first contact (offsets -0.3 to +0.9 cm), and that happened while the fingers were partly closed. So the final centring is tied to the finger readings, and a gate that holds the fingers fully open would let the hand sink with the carton about 1.5 cm off-centre, close to one finger. A better-behaved variant would let the policy start closing as it intends, but stop the gap from going below a floor (about 6 cm) until the hand is low enough. To see whether that keeps the centring, I will measure the lateral zero crossing for several finger readings: fully open, gap 6.5 and 5.5 cm static, and the same gaps with closing velocity. If a partly closed reading moves the crossing toward zero, the gap-floor gate is the better design. If the crossing stays near +1.5 cm regardless, the finger readings are not the lever.

```python
# typical finger velocity readings while closing before contact
vq=[]
for d in (tr,tg):
    for e in range(d['obs'].shape[0]):
        fm = first_move(d,e); obs = d['obs'][e]; gap = obs[:,60]-obs[:,61]
        m = (np.arange(500)<fm)&(np.arange(500)>20)&(gap<0.075)&(gap>0.05)&(obs[:,62]<-0.01)
        vq.append(obs[m][:,60:64])
vq = np.concatenate(vq); print('closing-finger readings (qpos1,qpos2,qvel1,qvel2) median:', np.round(np.median(vq,0),4), 'n', len(vq))
def set_fingers(X, gap, closing):
    X = X.copy(); X[:,60] = gap/2; X[:,61] = -gap/2
    v = 0.12 if closing else 0.0
    X[:,62] = -v; X[:,63] = v; return X
def lat_equilibrium(X, W, fing, dzv):
    Rg = Rot.from_quat(X[:, 52:56]); ry=[]; vy=[]; vz=[]; gr=[]
    for dy in (-0.02,-0.01,0.0,0.01,0.02):
        dw = Rg.apply(np.tile([0, dy, 0], (len(X),1))) + np.array([0,0,dzv])
        Xd,_,_ = displace(X, dw); Xd = set_fingers(Xd, *fing)
        o = raw_out(W, Xd); vg = gframe(Xd, cart_cmd(Xd, o))*1000
        ry.append(true_rel(Xd)[:,1].mean()); vy.append(vg[:,1].mean()); vz.append((cart_cmd(Xd,o)[:,2]*1000).mean()); gr.append(o[:,7].mean())
    ry=np.array(ry); vy=np.array(vy)
    sl, ic = np.polyfit(ry, vy, 1)
    return -ic/sl, sl/1000, np.mean(vz), np.mean(gr)
for name,d in (('TARGET',tg),('TRAIN',tr)):
    X = approach_states(d, 0.07, 0.10)
    if len(X)>500: X = X[np.random.RandomState(1).choice(len(X),500,replace=False)]
    print(name, 'n', len(X))
    for dzv in (-0.02,-0.04):
        for fing in ((0.0798,False),(0.07,True),(0.065,False),(0.065,True),(0.06,False),(0.06,True),(0.055,False),(0.055,True),(0.05,True)):
            eq, sl, vz, gr = lat_equilibrium(X, Worig, fing, dzv)
            print('   lowered %d cm, fingers gap %.4f %-7s: lateral zero at rel_y %+.2f cm (slope %.2f /step), cmd world dz %+6.1f mm, grip raw %+.2f'%(-dzv*100, fing[0], 'closing' if fing[1] else 'static', eq*100, sl, vz, gr))
```