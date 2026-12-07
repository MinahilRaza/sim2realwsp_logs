HYPOTHESIS: the target pot is larger in body (wall at ±8.4 instead of ±7 cm, rim and handle-loop tops 2.8 cm higher) and its handles sit 1.4 cm farther out. Because the descent is open-loop and the lateral alignment is too slow for the earlier arrival at rim height, the grippers come down 3-6 cm farther inboard than in training. A finger then lands on the raised rim or loop (robot1's finger often on the rim while it targets the side bar).

The grasp geometry is not what I assumed:
- robot1 normally grasps a radial side bar of the loop (grip site about 4.5 cm tangential off the handle centre, fingers spread mostly tangentially);
- robot0 grasps the outer bar or near the corner, with mixed finger orientation;
- in target stalls the grip site is 1.9-2.0 cm above the bar centre and 4.7-6.1 cm inboard, so with the 30-50° finger yaw the inner finger reaches the pot rim.

So I'll build a geometric contact check: finger pads from FK and finger opening, the pot walls and loop bars in the pot frame scaled to each geometry, and pad bottom about 0.9 cm below the grip site, calibrated from recorded stall heights. It predicts the first step a pad comes down on top of the rim or loop. I'll validate it on recorded episodes against observed stalls in both environments. If it agrees well (most target stalls predicted, few false alarms in training), I can use it with the surrogate to score approach edits.

```python
def pad_points(O, r, b=0.009):
    """returns world points [N,P,3] on the two pad bottoms"""
    qs=slice(19,26) if r==0 else slice(69,76); P=P0 if r==0 else P1
    pos,R=fk_full(O[:,qs],P); Rh=R@QOFF[(0,'eef_quat')]
    p=np.abs(O[:,65] if r==0 else O[:,115])
    fx=Rh[:,:,0]; fy=Rh[:,:,1]
    pts=[]
    for s in (-1,1):
        for dy in (0.002,0.01,0.018):
            for dx in (-0.009,0,0.009):
                pt=pos+fy*(s*(p+dy))[:,None]+fx*dx; pt=pt.copy(); pt[:,2]=pos[:,2]-b; pts.append(pt)
    return np.stack(pts,1)
def obstacle_mask(O, r, pts, W, H):
    ax=handle_axis(O,r); tg_=np.stack([-ax[...,1],ax[...,0]],-1)
    rel=pts[:,:,0:2]-O[:,None,0:2]
    u=(rel*ax[:,None,:]).sum(-1); v=(rel*tg_[:,None,:]).sum(-1)
    wall=((np.abs(u)>=W-0.011)&(np.abs(u)<=W+0.002)&(np.abs(v)<=W+0.002))|((np.abs(v)>=W-0.011)&(np.abs(v)<=W+0.002)&(np.abs(u)<=W+0.002))
    cbar=(np.abs(u-H)<=0.011)&(np.abs(v)<=0.056)
    sbar=(np.abs(np.abs(v)-0.045)<=0.011)&(u>=W-0.002)&(u<=H+0.002)
    # other handle (opposite side) also exists but irrelevant
    return wall|cbar|sbar
def predict_landing(O, r, W, b=0.009, eps=0.003):
    pts=pad_points(O,r,b); m=obstacle_mask(O,r,pts,W,W+0.085)
    top=O[:,2]+W
    low=pts[:,:,2]<=top[:,None]+eps
    hit=(m&low).any(1)
    # require the gripper to not already straddle: we flag first hit while grip site above top
    above=O[:,56 if r==0 else 106]>top
    t=np.where(hit&above)[0]
    return int(t[0]) if len(t) else -1
res=[]
for nm,OO,W in [('train',O_tr,0.07),('target',O_tg,0.084)]:
    for e in range(len(OO)):
        for r in (0,1):
            tl=predict_landing(OO[e,:150],r,W)
            st,ts,tb=stall_info(OO[e,:200],r)
            res.append((nm,e,r,tl,st,ts))
R_=pd.DataFrame(res,columns=['env','e','r','t_land','stall','t_stall'])
R_['pred']=R_.t_land>=0
print(pd.crosstab([R_.env,R_.pred],R_.stall))
print(R_[(R_.env=='target')][['e','r','t_land','stall','t_stall']].T.to_string())
```