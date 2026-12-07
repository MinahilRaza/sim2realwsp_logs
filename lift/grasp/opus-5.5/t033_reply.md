HYPOTHESIS: The target cube is about 3× heavier. The policy's lift/hold commands carry payload compensation sized for the light cube (stalls, sag), and heavy cubes fall out of the grasp more often. After a drop the policy often deadlocks, hovering with a closed empty gripper, which is already its dominant failure mode in training.

The failure inventory is informative. All 9 training failures lifted the cube and later lost it; 5 of them end in the same deadlock as target ep 15 (gripper fully closed on nothing, w ≈ 0.001, hovering ~5 cm from the cube at z ≈ 0.87 m), 2 are closed on a mis-held cube and 2 are open. The target adds two new modes, never lifting at all: the ep-6 stall and the ep-16 tilted-cube deadlock. Next I will quantify how much the heavier cube raises the drop rate: the fraction of episodes in which a lifted cube falls back below 0.83 m at any time, in the 100 training episodes, the 20 matched training episodes and the 20 target episodes, along with the phase (lift-off vs mid-hold) when drops happen. Much more frequent drops in the target, concentrated at lift-off, would make drops the main heavy-cube effect. In that case, beyond the payload feed-forward, the policy's response to a lost cube (reopen and regrasp) becomes a relevant pathway to examine.

```python
def drops(O,n):
    out=[]
    for i in range(n):
        cz=O[i,:,2]; up=np.where(cz>0.84)[0]
        if len(up)==0: out.append((i,None,[])); continue
        ev=[]; held=False
        for t in range(up[0],500):
            if cz[t]>0.84: held=True
            if held and cz[t]<0.83: ev.append(t); held=False
        out.append((i,up[0],ev))
    return out
dt=drops(Otr,100); dg=drops(Otg,20)
ntr=sum(1 for x in dt if x[2]); n20=sum(1 for x in dt[:20] if x[2]); ntg=sum(1 for x in dg if x[2])
print('episodes with >=1 drop: train %d/100, matched train %d/20, target %d/20'%(ntr,n20,ntg))
print('train drop latency after first lift', [ (x[0], [e-x[1] for e in x[2]]) for x in dt if x[2]])
print('target drops', [ (x[0], [e-x[1] for e in x[2]]) for x in dg if x[2]])
print('never lifted: train', [x[0] for x in dt if x[1] is None], 'target', [x[0] for x in dg if x[1] is None])
```