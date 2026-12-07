HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the trigger comes late and low, are hit hardest.

The training recordings remove the overshoot worry. Grasps where the grip site is past the carton axis at first contact succeed every time: 15 of 15 between 0.5 and 1.5 cm past, 26 of 26 between 0 and 0.5 cm past. The harmful side is being short of the carton: success is 0.88 at 0.5-1.0 cm short and 0.29 beyond 1 cm short, and that is where the far cartons sit (median 0.8 cm short, up to 3 cm). So the forward drift of an open-handed descent moves the hand in the tolerated direction for near cartons and in the helpful direction for far ones, and the hold-open gate stays. The sideways offset matters more: training success falls from 0.95-1.00 near the centre to 0.6-0.8 when the carton is 0.5 cm or more toward one finger, and the failed target episodes are 1.1-3.0 cm off to that side. I will therefore measure the sideways equilibrium of the open-fingered hand in horizontal terms, for near and far cartons at heights around the release, and how far the closing sweep would move it, to see whether the gated grasp ends up centred.

```python
def side_scan(XB, W, h_t, gap=0.0798, v=0.0, vs=0.85):
    res=[]
    sf, sd0, _, f = horiz_geom(XB)
    for side_t in (-0.02,-0.01,0.0,0.01,0.02):
        h0 = XB[:,51]-XB[:,9]
        R = Rot.from_quat(XB[:,52:56]).as_matrix(); l = R[:,:,1].copy(); l[:,2]=0; l/=np.linalg.norm(l,axis=1,keepdims=True)
        dw = f*(sf - 0.0)[:,None] + l*(sd0 - side_t)[:,None]; dw[:,2] = h_t - h0
        Xd,_,_ = displace(XB, dw); Xd = set_fingers2(Xd, gap, v); Xd[:,35:42] *= vs; Xd[:,42:49] *= vs
        o = raw_out(W, Xd); c = cart_cmd(Xd, o)*1000
        R2 = Rot.from_quat(Xd[:,52:56]).as_matrix(); l2 = R2[:,:,1].copy(); l2[:,2]=0; l2/=np.linalg.norm(l2,axis=1,keepdims=True)
        _, sd_new, _, _ = horiz_geom(Xd)
        res.append((sd_new.mean(), (c*l2).sum(1).mean()))
    res = np.array(res); sl, ic = np.polyfit(res[:,0], res[:,1], 1)
    return res, -ic/sl, sl/1000
for lab_,XB in (('NEAR',Xnear),('FAR',Xfar)):
    print(lab_, 'recorded side offset in these states: mean %+.3f'%horiz_geom(XB)[1].mean(), '| roll (z of closing axis) mean %.2f'%Rot.from_quat(XB[:,52:56]).as_matrix()[:,2,1].mean())
    for h_t in (0.07, 0.055, 0.045):
        for fing,fl in (((0.0798,0.0),'open static'),((0.07,-0.04),'gap .07 closing'),((0.06,-0.04),'gap .06 closing')):
            res, eq, sl = side_scan(XB, Worig, h_t, fing[0], fing[1])
            print('   h %.3f %-16s: side offset -> cmd side: '%(h_t, fl) + ' '.join('%+.3f:%+6.1f'%(a,b) for a,b in res) + ' | zero at side %+.2f cm, slope %.2f/step'%(eq*100, sl))
```