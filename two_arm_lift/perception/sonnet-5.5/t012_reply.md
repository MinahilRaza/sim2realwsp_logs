HYPOTHESIS: the target environment's pot-position sensor has a constant +9.8 mm world-x bias plus about 3 mm white noise on all pot and handle position inputs. In closed loop the bias offsets the hand's final position relative to the real handle (hand ≈ real handle − learned offset + bias). For robot0 this pushes the grip off the handle, so it never forms a grasp, and the pot is then lifted on one side only (tilted) or not at all.

The failure summary is clear: in 6 of the 8 target failures whose training twin succeeded, robot0 never or almost never grasps (g0frac 0 to 0.08; seeds 5, 7, 12, 37, 43, and also 11). Robot1 grasps normally (g1frac about 0.7 to 0.9). Seeds 11 and 12 end tilted at about 31 to 33° with dz 2.5 cm, i.e. lifted by robot1 alone. Seeds 30, 33 and 36 also fail in training. To understand why the x bias hurts robot0 more than robot1, I will express the handle-relative hand position at grasp onset in the pot frame for both robots in training, and the bias-corrected positions in the target. A world-x shift of +1 cm acts in opposite directions along the two handles, because the robots face each other. If robot0's learned grip point sits near one end of its handle bar, or the shift points toward the pot wall for robot0, that explains the asymmetry.

```python
def yaw(q):  # q x,y,z,w
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
def to_pot(v, yw):
    c,s=np.cos(-yw),np.sin(-yw)
    return np.stack([c*v[...,0]-s*v[...,1], s*v[...,0]+c*v[...,1], v[...,2]],-1)
# handle offset in pot frame
yw_tr = yaw(f(O_tr[:,0],'pot_quat'))
print('pot yaw deg range', np.round(np.degrees([yw_tr.min(), yw_tr.max()]),1))
h0_rel = to_pot(f(O_tr[:,0],'handle0_xpos')-f(O_tr[:,0],'pot_pos'), yw_tr); h1_rel = to_pot(f(O_tr[:,0],'handle1_xpos')-f(O_tr[:,0],'pot_pos'), yw_tr)
print('handle0 rel (pot frame) mm', np.round(h0_rel.mean(0)*1000,1), ' handle1', np.round(h1_rel.mean(0)*1000,1))
# g2h at grasp onset in pot frame (train) 
for r in [0,1]:
    vals=[]
    for e in range(100):
        t = tr['phase_first_step'][e,2+r]
        if t<0: continue
        g = f(O_tr[e,t],'gripper%d_to_handle%d'%(r,r)); yw=yaw(f(O_tr[e,t],'pot_quat'))
        vals.append(to_pot(g,yw))
    vals=np.array(vals)
    print('robot',r,'train g2h at grasp onset, pot frame mm: mean',np.round(vals.mean(0)*1000,1),'sd',np.round(vals.std(0)*1000,1))
    # bias in pot frame for these episodes
bias_potframe0 = to_pot(np.tile(bias_vec,(100,1)), yw_tr)
print('bias in pot frame: mean', np.round(bias_potframe0.mean(0)*1000,1), 'range y', np.round([bias_potframe0[:,1].min()*1000, bias_potframe0[:,1].max()*1000],1))
```