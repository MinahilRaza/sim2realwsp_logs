HYPOTHESIS: The target cube is about 3× heavier. The policy's payload compensation is sized for the light cube (stalls/sag, addressed by Fix A), and heavy cubes rotate out of marginal grasps. A cube rolled onto a side face reads as an out-of-distribution quaternion (tilt components ~6-8 standard deviations from the training mean), which locks the policy into a closed-gripper hover instead of a regrasp.

Training cubes start with yaw uniform over 0-360°, quaternions in the z ≥ 0 convention, and tilt components x, y with std ≈ 0.09. A 90°-rolled cube has x or y ≈ 0.5-0.7, i.e. 6-8 std, large but below the clip of 10. Any of the four yaw-equivalent upright orientations is therefore in-distribution. I will run the causal test on the deadlocked states (training eps 57, 65, 89; target ep 15). For each, I replace the recorded quaternion with each of the four upright orientations equivalent under the cube's symmetry group (keeping the z ≥ 0 sign convention), then measure the policy's gripper command (mean a7, fraction negative) and vertical command. Recovered drops are the comparison. If canonicalised inputs make a7 turn negative (reopen), the deadlock is caused by the orientation reading. If a7 stays positive, the cause lies elsewhere (e.g. gripper width or position).

```python
def canon_all(q):
    cands = qmul(np.repeat(q[None],24,0), sym)
    zz = 1-2*(cands[:,0]**2+cands[:,1]**2)
    best = cands[zz>zz.max()-1e-3]
    best = best*np.where(best[:,2:3]<0,-1,1)
    yaws=2*np.arctan2(best[:,2],best[:,3]); o=np.argsort(np.mod(yaws,2*np.pi))
    return best[o]
cases=[('train',57,200,500),('train',65,200,500),('train',89,390,500),('target',15,130,500),('train',86,320,375),('train',8,464,498)]
for env,i,s,e in cases:
    O=(Otr if env=='train' else Otg)[i,s:e].copy()
    a=policy_act(Wor,O)
    line=f"{env} ep{i} t{s}-{e} tilt {tilt(O[:,3:7]).mean():.0f}: orig a7 mean {a[:,7].mean():+.2f} neg {np.mean(a[:,7]<0):.2f} uz {uz(a).mean()*1e3:+.1f}"
    for k in range(4):
        Oc=O.copy()
        for t in range(len(O)): Oc[t,3:7]=canon_all(O[t,3:7])[min(k,len(canon_all(O[t,3:7]))-1)]
        ac=policy_act(Wor,Oc)
        line+=f" | canon{k}: a7 {ac[:,7].mean():+.2f} neg {np.mean(ac[:,7]<0):.2f} uz {uz(ac).mean()*1e3:+.1f}"
    print(line)
```