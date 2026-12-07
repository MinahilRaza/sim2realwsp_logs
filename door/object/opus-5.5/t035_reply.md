HYPOTHESIS: The target handle contact has much lower (near-zero) friction. In training, brushing contacts drag the lever round, and the fingers squeezing the lever transmit the downward turning push and stay wedged open at 3–4 cm. In the target the same mixed-sign gripper commands squeeze the lever out of the fingers (they close freely). The hand then slides off the lever tip, and the network, reading closed fingers, drops its inward/turning push.

The onset analysis supports friction. In 7/20 training episodes the handle starts rotating while the hand is still ~10 cm out axially, a brushing contact whose normal is roughly along the lever's rotation axis, so it can only turn the lever through friction. In all 20 target episodes the same brushes produce no rotation at all. When the hand reaches the normal grasp position (axial ~1.2–2 cm), the onset position is the same in both environments (tangential −1.4 vs −1.1 cm), so the geometry looks unchanged. This makes a gripper-side recalibration attractive: keep the fingers open around the lever while turning, so they don't eject it and the network stays in its learned turning mode. To see how the network itself sets the gripper command, I'll sweep the gripper_qpos input on recorded turning states (training and target) and look at how a7 and its sign depend on finger opening. If the network already has a finger-opening feedback, scaling or offsetting that existing pathway would be the most "own-computation" way to make it hold the fingers open.

```python
ws=[0.005,0.01,0.015,0.02,0.025,0.03,0.035,0.04]
for name,O in [('tr',O_tr),('tg',O_tg)]:
    ph=phases(O); 
    idx=[(e,t) for e in range(20) for t in np.where(ph[e]==1)[0][::3]]
    obs=np.array([O[e,t] for e,t in idx])
    res=[]
    for w in ws:
        o=obs.copy(); o[:,60]=w; o[:,61]=-w; a=act(o); res.append((a[:,7].mean().round(2),(a[:,7]>0).mean().round(2)))
    print(name,'turning n',len(obs),'a7 mean / frac>0 vs finger opening:',list(zip(ws,res)))
    idx=[(e,t) for e in range(20) for t in np.where(ph[e]==2)[0][::5]]
    obs=np.array([O[e,t] for e,t in idx]); res=[]
    for w in ws:
        o=obs.copy(); o[:,60]=w; o[:,61]=-w; a=act(o); res.append((a[:,7].mean().round(2),(a[:,7]>0).mean().round(2)))
    print(name,'pulling n',len(obs),list(zip(ws,res)))
```