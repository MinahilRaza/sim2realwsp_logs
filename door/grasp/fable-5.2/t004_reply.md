HYPOTHESIS: The robot's free-space dynamics are unchanged; the target difference is most likely in the door mechanism (handle/latch resistance or hinge resistance/spring-back), which the policy's pulling and turning actions are not strong enough to overcome reliably.

The first steps of matched episodes are identical to about 1e-3 even where actions agree exactly, and those tiny differences then grow through the feedback loop, so the arm and controller look the same in both environments. That leaves the door assembly: target episodes turn the handle and open the door a little later, several end slightly below the 0.4 limit, and episode 1 opens to 0.303 and then drifts back to 0.271, which looks like something pulling the door closed. I will now look directly at door and handle kinematics: hinge angle and handle angle over time for matched episodes, hinge velocity during the opening phase, and what the hinge does late in the episode once it is open (does it hold at the limit or sag back). A door that settles below 0.4 or creeps closed in the target but sits at the limit in training would confirm a restoring torque or extra resistance on the hinge; a slower or incomplete handle turn would point to the latch.

```python
def show(i, ts=(100,120,140,150,160,170,180,190,200,220,250,300,350,400,450,499)):
    print(f'=== ep {i}  train succ {int(tr["success"][i])}  target succ {int(tg["success"][i])}')
    print('  t      ', np.array(ts))
    print('  hinge tr', To[i,list(ts),6]); print('  hinge tg', Go[i,list(ts),6])
    print('  handl tr', To[i,list(ts),13]); print('  handl tg', Go[i,list(ts),13])
    print('  d     tr', np.linalg.norm(To[i,list(ts),10:13],axis=1)); print('  d     tg', np.linalg.norm(Go[i,list(ts),10:13],axis=1))
    print('  grip  tr', To[i,list(ts),60]-To[i,list(ts),61]); print('  grip  tg', Go[i,list(ts),60]-Go[i,list(ts),61])
for i in [0,1,3,7,10,16,18]:
    show(i)

# late-episode hinge: final value distribution, among episodes that opened
print('\nfinal hinge (target, all):', np.sort(Go[:,-1,6]).round(3))
print('final hinge (train, first 20):', np.sort(To[:20,-1,6]).round(3))
print('final hinge (train, all 100) quantiles:', np.quantile(To[:,-1,6],[0,.05,.1,.25,.5,.75,1]).round(3))
# hinge drift over last 200 steps
print('target hinge[499]-max:', (Go[:,-1,6]-Go[:,:,6].max(1)).round(3))
print('train  hinge[499]-max:', (To[:20,-1,6]-To[:20,:,6].max(1)).round(3))
```