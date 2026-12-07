HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

The remembered Panda geometry fits the recorded hand positions to 0.09 mm rms in both environments, so the Jacobian is trustworthy. For the frozen closed-hand state over a tipped cube (target ep15 and seven training episodes), the edited policy does what the original does when it has closed on nothing above an upright cube: it raises the hand (+0.67 mm/step vertical) and re-opens (a7 +0.55 -> -0.65), which is the start of the learned re-grasp cycle.

The open-hand tipped-cube steps in training episodes 37, 84 and 86 are less clear. The edited policy commands a fast hand motion (2.8 mm/step against 0.8 in a normal approach) of which only about 20% points at the cube. I need to see where the hand sits relative to the cube there and which way it is sent. I will print the relative position and commanded velocity components per episode, and compare with what the original policy commands for an upright cube at the same relative geometry. If the motion is a sideways re-alignment matching the upright-cube behaviour, the edit is consistent; if it runs away from the cube, the tilt edit would cost training successes and I should consider a partial version.

```python
import numpy as np
orig = {n: load_original(n) for n in ['W0','b0','W1','b1','W2','b2']}; ed = current_weights()
def vel(W, o):
    a = policy_act(W, o); J = jac(o[:, 10:17])
    return np.einsum('nij,nj->ni', J, a[:, :7]) * 2.5, a
E = otr.shape[0]; t = np.broadcast_to(np.arange(500), (E, 500))
opening = otr[..., 56] - otr[..., 57]; g2c = np.linalg.norm(otr[..., 7:10], axis=-1); tl = tilt_deg(otr); cz = otr[..., 2] - 0.80
m_open_tip = (opening > 0.07) & (g2c > 0.03) & (tl > 45)
print('TRAIN open hand + tipped cube; per episode: steps, t range, cube pos rel. table centre (mm), cube z, gripper-to-cube vector (mm), hand height above table, commanded hand velocity (mm/step) orig -> edit, a7')
for e in [37, 84, 86]:
    m = m_open_tip[e]; o = otr[e][m]; ts = np.where(m)[0]
    v0, a0 = vel(orig, o); v1, a1 = vel(ed, o)
    print(f' ep{e}: n={m.sum()} t={ts.min()}..{ts.max()} success={bool(Dtr["success"][e])} | cube xy {np.round(1000*np.median(o[:,0:2],0),0)} z {1000*(np.median(o[:,2])-0.8):.0f} tilt {np.median(tl[e][m]):.0f}'
          f' | g2c {np.round(1000*np.median(o[:,7:10],0),0)} | hand z {1000*(np.median(o[:,47])-0.8):.0f} | v orig {np.round(np.median(v0,0),2)} -> edit {np.round(np.median(v1,0),2)} | a7 {a0[:,7].mean():+.2f} -> {a1[:,7].mean():+.2f}')
    # joint-space view of the edited action
    print(f'        edited arm action median {np.round(np.median(a1[:,:7],0),2)} | orig {np.round(np.median(a0[:,:7],0),2)}')
    # equivalent upright cube: zero tilt components, renormalise z,w ; evaluate ORIGINAL policy
    ou = o.copy(); n = np.sqrt(ou[:,5]**2 + ou[:,6]**2); ou[:,3:5] = 0; ou[:,5] /= n; ou[:,6] /= n
    vu, au = vel(orig, ou)
    print(f'        ORIGINAL policy on equivalent upright cube: v {np.round(np.median(vu,0),2)} a7 {au[:,7].mean():+.2f} | |edit - upright-orig| arm {np.abs(a1[:,:7]-au[:,:7]).mean():.3f}')
# reference: original policy, upright cube, open hand, similar geometry (hand 30-80 mm from cube), where does it send the hand?
m_ref = (opening > 0.07) & (g2c > 0.03) & (g2c < 0.08) & (tl < 2)
o = otr[m_ref]; v0, a0 = vel(orig, o)
print(f'\nreference (original policy, upright cube, open hand, 30-80 mm away): n={m_ref.sum()}, g2c median {np.round(1000*np.median(o[:,7:10],0),0)} mm, hand z {1000*(np.median(o[:,47])-0.8):.0f} mm, v median {np.round(np.median(v0,0),2)}, speed {np.median(np.linalg.norm(v0,axis=1)):.2f} mm/step')
# hand-height distribution in normal operation vs in the tipped states
print('hand height above table (mm): normal approach end (opening>0.07, g2c<0.03) median', round(1000*(np.median(otr[(opening>0.07)&(g2c<0.03)][:,47])-0.8),1))
# what happened in these episodes just before: timeline of ep84
for e in [84, 37, 86]:
    print(f' ep{e} timeline (t: opening mm, cube z mm, tilt deg, g2c mm, hand z mm):', [(int(tt_), int(1000*opening[e,tt_]), int(1000*cz[e,tt_]), int(tl[e,tt_]), int(1000*g2c[e,tt_]), int(1000*(otr[e,tt_,47]-0.8))) for tt_ in range(80, 500, 35)])
```