HYPOTHESIS: the weak target gripper cannot push the hand away from the door-side obstacle while finger 1 opens (training relies on the strong finger displacing the compliant arm), so finger 1 jams and the grasp wedges; after the handle turn the weak pinch slips and the hooked pull is lossy, so late pulls stall or lose ground

Target ep 1 shows the policy keeps commanding a pull (joints 2–3 ≈ +0.45/+0.6) while the arm is static and the door drifts shut as the lever slides on the hooked finger; the same commands in training creep the door open to 0.374. Before choosing between fixes I will verify the "hand recedes" mechanism in the gripper's own finger-axis frame: during finger-1 opening (q0 0.015→0.037) the handle offset along the finger axis should increase by ~1 cm in training (hand pushed away from the obstacle) and stay constant in the wedged target episodes. I will compute this for all training and target episodes, along with the finger-1 jam position, to see whether a lateral standoff change of ~1 cm would consistently avoid the jam.

```python
def recession(o):
    q0=o[:,60]; t_a=np.argmax((q0>0.015)&(np.arange(500)>25)); 
    reached=(q0>0.036)&(np.arange(500)>t_a)
    t_b=np.argmax(reached) if reached.any() else min(t_a+30,499)
    ya=quat_to_R(o[t_a,52:56]).T@o[t_a,10:13]; yb=quat_to_R(o[t_b,52:56]).T@o[t_b,10:13]
    return t_a,t_b,ya[1],yb[1],ya[2],yb[2],q0[t_b]
R_tr=np.array([recession(tr['obs'][e]) for e in range(100)]); R_tg=np.array([recession(tg['obs'][e]) for e in range(20)])
print('TRAIN: finger-axis handle offset at q0=0.015 -> at q0=0.036: mean %.4f -> %.4f (delta %.4f, std %.4f); approach-axis offset %.4f -> %.4f; steps %.1f'%(R_tr[:,2].mean(),R_tr[:,3].mean(),(R_tr[:,3]-R_tr[:,2]).mean(),(R_tr[:,3]-R_tr[:,2]).std(),R_tr[:,4].mean(),R_tr[:,5].mean(),(R_tr[:,1]-R_tr[:,0]).mean()))
print('TARGET per episode: ep, t_a, t_b, y_a, y_b, delta_y, z_a, z_b, q0 at t_b')
for e in range(20):
    r=R_tg[e]; print(e, int(r[0]), int(r[1]), f'{r[2]:+.4f} {r[3]:+.4f} d={r[3]-r[2]:+.4f} | z {r[4]:+.4f} {r[5]:+.4f} | q0 {r[6]:.4f}', 'succ',int(tg['success'][e]))
print('train delta_y distribution: ', np.round(np.percentile(R_tr[:,3]-R_tr[:,2],[5,25,50,75,95]),4))
```