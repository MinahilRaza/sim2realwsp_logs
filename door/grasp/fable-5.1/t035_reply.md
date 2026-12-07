HYPOTHESIS: the weak target gripper cannot complete finger-1 opening when the door-side pad meets an obstacle (door face/handle base or shaft) that the strong training gripper shoves through, producing wedges; the weak pinch also slips under pull load, making late pulls lossy

The hand does not recede along the finger axis in training (Δ≈+0.001 m), so the strong finger is not pushing the arm away; it must be shoving the obstacle itself (the lever rotates +0.1 rad during opening) or sliding past it. The jam position varies (0.023, 0.031–0.034, 0.036), which suggests the obstacle's distance varies with door yaw and alignment. I will compute, at the moment finger 1 passes 0.015, the door body's offset along the gripper finger axis (and the implied door-face position ≈ center offset minus half thickness) for all episodes and compare it with the finger-1 jam position in the target; if the jam positions line up with the implied face position (minus pad thickness), the obstacle is the door face and a lateral standoff change is the right remedy.

```python
rows=[]
for name,data,E in [('train',tr,100),('target',tg,20)]:
    for e in range(E):
        o=data['obs'][e]; q0=o[:,60]; t=np.argmax((q0>0.015)&(np.arange(500)>25))
        R=quat_to_R(o[t,52:56]); d_door=R.T@o[t,7:10]; d_h=R.T@o[t,10:13]
        # jam position: max q0 reached within 40 steps after t (finger 1)
        q0max=q0[t:t+40].max(); q1min=o[t:t+40,61].min()
        rows.append(dict(env=name,ep=e,door_y=d_door[1],door_x=d_door[0],door_z=d_door[2],handle_y=d_h[1],handle_x=d_h[0],q0max=q0max,q1min=q1min))
D=pd.DataFrame(rows)
print(D[D.env=='train'][['door_x','door_y','door_z','handle_x','handle_y','q0max','q1min']].describe().loc[['mean','std','min','max']].round(4))
print(D[D.env=='target'][['ep','door_x','door_y','door_z','handle_x','handle_y','q0max','q1min']].round(4).to_string())
print('corr (target) door_y vs q0max:', np.corrcoef(D[D.env=='target'].door_y, D[D.env=='target'].q0max)[0,1].round(3), ' handle_y vs q0max:', np.corrcoef(D[D.env=='target'].handle_y, D[D.env=='target'].q0max)[0,1].round(3))
```