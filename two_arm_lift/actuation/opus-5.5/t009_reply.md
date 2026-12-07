HYPOTHESIS: robot0's joint impedance damping is roughly halved in the target environment, so whenever the policy commands large (often saturated) joint deltas, robot0 moves up to about 2x faster and overshoots (steady speed for a = 1 is kp·0.05/kd ≈ 0.18 rad/s in training vs ≈ 0.35 rad/s with half the damping). This disturbs its own grasp and the pot, which robot1 then also fails to grasp.

The network already contains velocity feedback on robot0: the diagonal of ∂a/∂v is about −2 to −5 per rad/s on most joints (j1 ≈ +0.5), with strong cross-joint terms. But 15–50% of robot0's arm actions are saturated at ±1, so any correction added before the output clip is lost when the pre-clip value is far beyond ±1. I need to know how large the pre-clip outputs are (that decides whether an additive velocity correction can act), and how the extra speed shows up in the target rollouts: joint speed per phase, and pot displacement/rotation before the grasps. I will also print the normalisation constants (clip_obs, the velocity std) and check robot0's gripper finger response. Pre-clip values mostly within ±1.5 would make an additive or rescaling fix workable. Pot displacement concentrated in the target failures would confirm the mechanism robot0 overshoot → pot disturbed → grasp failures.

```python
print({k:(np.shape(v) if np.ndim(v) else v) for k,v in NORM.items()})
print('clip_obs', NORM['clip_obs'], 'epsilon', NORM['epsilon'])
def pre_all(d):
    return preclip(W, d['obs'].reshape(-1,119)).reshape(d['obs'].shape[0],500,16)
P_tr = pre_all(tr); P_tg = pre_all(tg)
print('match target actions', np.abs(np.clip(P_tg,-1,1)-tg['actions']).max())
for name,P in [('train',P_tr),('target',P_tg)]:
    a = np.abs(P[...,0:7])
    print(name,'robot0 |pre| percentiles 50/75/90/99 per joint:\n', np.round(np.percentile(a.reshape(-1,7),[50,75,90,99],axis=0),2))
# joint speed by phase
for name,d in [('train',tr),('target',tg)]:
    v0 = np.abs(d['obs'][:,:,40:47]).mean(-1); v1 = np.abs(d['obs'][:,:,90:97]).mean(-1)
    print(name, 'mean|v| robot0 steps 0-20,20-60,60-200,200-500:', [round(float(v0[:,a:b].mean()),3) for a,b in [(0,20),(20,60),(60,200),(200,500)]],
          ' robot1:', [round(float(v1[:,a:b].mean()),3) for a,b in [(0,20),(20,60),(60,200),(200,500)]])
# pot displacement in xy and yaw change before step 60, train vs target matched
def yaw(q): x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]; return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
for e in range(20):
    dtr = np.linalg.norm(tr['obs'][e,:80,0:2]-tr['obs'][e,0,0:2],axis=-1).max(); dtg = np.linalg.norm(tg['obs'][e,:80,0:2]-tg['obs'][e,0,0:2],axis=-1).max()
    ytr = np.abs(yaw(tr['obs'][e,:80,3:7])-yaw(tr['obs'][e,0,3:7])).max(); ytg = np.abs(yaw(tg['obs'][e,:80,3:7])-yaw(tg['obs'][e,0,3:7])).max()
    print('seed %2d %s  potXY shift tr %.3f tg %.3f | yaw chg tr %.2f tg %.2f deg' % (e, 'S' if tg['success'][e] else 'F', dtr, dtg, np.degrees(ytr), np.degrees(ytg)))
```