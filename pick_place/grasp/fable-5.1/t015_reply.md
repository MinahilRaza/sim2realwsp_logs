HYPOTHESIS: the target gripper actuates ~3x more slowly (finger speed 0.0207 vs ~0.06 m/s) while the policy's arm timing is configuration-driven, so the arm moves off before the fingers have closed on (or opened to release) the carton.

Key quantitative facts so far: joint speed at |a|=1 is ≈0.15 rad/s for free joints, outputs are often saturated (a linear rescale of W2 by s=1/3 slows the closing-window motion only ~2x, and s small enough for 3x would make ~15–20% of episodes time out), and joint_acc is not a finite-difference of joint_vel (so its scaling under a slowdown is unclear). Before deciding between a global time dilation and a finger-motion-gated brake, I measure the actual timing margins from the data: in training, how many steps after the close command does the hand start moving away (and how far), versus how long the slow fingers need to reach the carton width (~0.0245 m per finger); the same for the release (steps from open command to drop, and hand drift in that time).

```python
def close_onset(cmd):
    for t in range(len(cmd)-4):
        if (cmd[t:t+4]>0.5).all() and cmd[max(0,t-1)] <= 0.5: return t
    return None
rows=[]
for e in range(100):
    cmd = tr['actions'][e,:,7]; cl = close_onset(cmd)
    g = tr['phase_first_step'][e,1]
    if cl is None or g<0: continue
    eef = tr['obs'][e,:,49:52]; gq = tr['obs'][e,:,60]
    disp = np.linalg.norm(eef[cl:cl+40,:2]-eef[cl,:2],axis=1)
    t15 = np.argmax(disp>0.015) if (disp>0.015).any() else 40
    # steps for finger to go from gq[cl] to 0.0245 at target speed
    need = (gq[cl]-0.0245)/0.00103
    rows.append((e, cl, g-cl, t15, gq[cl], need, eef[cl,2]-tr['obs'][e,cl,9]))
rows=np.array(rows)
print('n', len(rows))
print('grasp registered after close cmd (steps): median %.1f, 10-90 pct %s' % (np.median(rows[:,2]), np.percentile(rows[:,2],[10,90])))
print('hand moved >1.5cm horiz after close cmd (steps): median %.1f, 10-90 pct %s' % (np.median(rows[:,3]), np.percentile(rows[:,3],[10,90])))
print('gq at close cmd: median %.4f, 10-90 %s' % (np.median(rows[:,4]), np.percentile(rows[:,4],[10,90]).round(4)))
print('steps slow fingers need to reach 0.0245 from gq at close: median %.1f, 10-90 %s' % (np.median(rows[:,5]), np.percentile(rows[:,5],[10,90]).round(1)))
print('dz (eef z - milk z) at close cmd: median %.3f, 10-90 %s' % (np.median(rows[:,6]), np.percentile(rows[:,6],[10,90]).round(3)))
print('fraction episodes where slow-finger need < time to 1.5cm move:', (rows[:,5] < rows[:,3]).mean())
# release: open command onset after carry, time to drop (carton z falls below 0.95), hand drift
rows2=[]
for e in range(100):
    pl = tr['phase_first_step'][e,4]; 
    if pl<0: continue
    cmd = tr['actions'][e,:,7]; 
    # last step before pl where cmd>0 then first step cmd<-0.5 before pl
    op=None
    for t in range(pl, 0, -1):
        if cmd[t] > 0.5: op=t+1; break
    if op is None: continue
    eef = tr['obs'][e,:,49:52]; mz = tr['obs'][e,:,9]
    gq = tr['obs'][e,:,60]
    rows2.append((e, op, pl-op, np.linalg.norm(eef[pl,:2]-eef[op,:2]), gq[op]))
rows2=np.array(rows2)
print('\nrelease: steps open-cmd -> place: median %.1f, 10-90 %s' % (np.median(rows2[:,2]), np.percentile(rows2[:,2],[10,90])))
print('hand drift during that: median %.3f m, 90pct %.3f' % (np.median(rows2[:,3]), np.percentile(rows2[:,3],90)))
print('gq at open cmd median %.4f -> slow fingers need %.1f steps to reach 0.0245' % (np.median(rows2[:,4]), (0.0245-np.median(rows2[:,4]))/0.00103))
```