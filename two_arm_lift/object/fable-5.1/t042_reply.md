HYPOTHESIS: The target pot is geometrically larger (pot centre sits 1.4 cm higher and handles 2.8 cm higher at t=0, consistent with a ~1.2× scaled pot), so the handles are higher and further apart than the policy anticipates and the arms miss/under-reach them.

The matched table shows the failures are mostly reach failures (reach0/reach1 never or late, no grasp), not lift failures: the pot sits at z=0.884 in the target vs 0.870 in training, and the handles at 0.958 vs 0.930, which matches a uniform scale-up of the pot by ≈1.2 (body height 14→16.8 cm, handle height 13→15.8 cm). If so the handle separation should also grow from 31 cm to ≈37 cm and each handle sits ~3 cm farther out and ~3 cm higher relative to the gripper's start. I now check handle separation, handle offsets from the pot centre, and the gripper-to-handle vectors at t=0 and during the reach, and whether the arms stop short (at the location where the handle would have been in training) in target episodes. Confirmation would be a constant ~1.2 ratio in all pot dimensions and arm trajectories ending ~3 cm short of the real handle.

```python
o_tr=tr['obs']; o_tg=tg['obs']
def geom(o,name):
    sep = np.linalg.norm(o[:,0,7:10]-o[:,0,10:13],axis=1)
    h0off = o[:,0,7:10]-o[:,0,0:3]; h1off=o[:,0,10:13]-o[:,0,0:3]
    print(name,'handle sep t0 mean',sep.mean().round(4),'std',sep.std().round(4))
    print(name,'handle0 offset from pot centre: horiz',np.linalg.norm(h0off[:,:2],axis=1).mean().round(4),'z',h0off[:,2].mean().round(4))
    print(name,'handle1 offset from pot centre: horiz',np.linalg.norm(h1off[:,:2],axis=1).mean().round(4),'z',h1off[:,2].mean().round(4))
    print(name,'pot xy t0 mean',o[:,0,0:2].mean(0).round(4),'std',o[:,0,0:2].std(0).round(4))
geom(o_tr,'train'); geom(o_tg,'target')
# matched seeds: compare initial pot pos/quat & joints
for i,s in enumerate(seeds_tg[:6]):
    j=int(np.where(seeds_tr==s)[0][0])
    print('seed',s,'pot t0 tr',o_tr[j,0,0:3].round(4),'tg',o_tg[i,0,0:3].round(4),'quat tr',o_tr[j,0,3:7].round(3),'tg',o_tg[i,0,3:7].round(3))
    print('   q0 diff max',np.abs(o_tr[j,0,19:26]-o_tg[i,0,19:26]).max().round(4),'q1 diff max',np.abs(o_tr[j,0,69:76]-o_tg[i,0,69:76]).max().round(4))
# min distance of eef to handle during episode (reach quality)
def mind(o):
    d0=np.linalg.norm(o[:,:,13:16],axis=2); d1=np.linalg.norm(o[:,:,16:19],axis=2)
    return d0, d1
d0tr,d1tr=mind(o_tr); d0tg,d1tg=mind(o_tg)
print('train min dist eef0-h0 (median over eps)',np.median(d0tr.min(1)).round(3),'eef1-h1',np.median(d1tr.min(1)).round(3))
print('target min dist eef0-h0',np.round(d0tg.min(1),3))
print('target min dist eef1-h1',np.round(d1tg.min(1),3))
```