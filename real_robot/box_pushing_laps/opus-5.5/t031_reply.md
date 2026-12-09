HYPOTHESIS: Tilt-related observation components are shifted in the target: box_rot R20/R21 ≈ -0.04/-0.08 from the box-marker tilt, R02 ≈ -0.03 vs +0.09 because the base is level instead of nose-up, and ee_to_box z is 6 cm lower. These shifts are only about 1 training sd, so they probably contribute less than the clipped, delayed base commands, but their effect on the actions has not been measured.

Training boxes are not always upright (R22 1st percentile -0.07, so they sometimes tip), and the training base's nose-up pitch puts R02 ≈ +0.09. In the target the base is level but the mocap box frame is tilted about 5°, so tilt shows up in R20/R21 instead. All these shifts are within about 1.2 training sd. Next I'll measure the effect of each on the actions with counterfactual forward passes on target observations. (a) Remove the spurious box tilt by replacing box_rot with its pure-yaw part. (b) Additionally rotate box_rot into a 5° nose-up base frame like training's. (c) Raise ee_to_box z by 6 cm. (d) All together. I'll report the mean absolute change of clipped actions per channel and how often the sign of the vy/wz command flips. If these corrections change actions by only about 0.01-0.03 (like the gravity test), the observation-side tilt is ruled out and the command-path explanation stands.

```python
def yaw_only_rot(o):
    o=o.copy(); c=o[:,22]; s=o[:,25]  # R00=cos, R10=sin of relative yaw
    nrm=np.hypot(c,s); c,s=c/nrm,s/nrm
    R=np.zeros((len(o),3,3)); R[:,0,0]=c; R[:,0,1]=-s; R[:,1,0]=s; R[:,1,1]=c; R[:,2,2]=1
    o[:,22:31]=R.reshape(len(o),9); return o
def pitch_base(o, th):  # base pitched by th (nose-up negative?) : R_rel = Ry(th)^T R
    o=o.copy(); R=o[:,22:31].reshape(-1,3,3); c,s=np.cos(th),np.sin(th); Ry=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    o[:,22:31]=np.einsum('ij,njk->nik',Ry.T,R).reshape(-1,9); return o
base=act(W,tg_s)
o_a=yaw_only_rot(tg_s)
# choose sign so that R02 median matches training (+0.09)
for th in [np.radians(5),-np.radians(5)]:
    print('pitch',np.degrees(th),'R02 med',np.median(pitch_base(o_a,th)[:,24]).round(3))
th=np.radians(5) if np.median(pitch_base(o_a,np.radians(5))[:,24])>0 else -np.radians(5)
o_b=pitch_base(o_a,th)
o_c=tg_s.copy(); o_c[:,21]+=0.06
o_d=o_b.copy(); o_d[:,21]+=0.06; o_d[:,6:9]=o_d[:,6:9]+(pg_med_tr-np.array([0,0,-1.]))
for nm,o in [('a yaw-only box_rot',o_a),('b +5deg base pitch',o_b),('c ee_z+0.06',o_c),('d all + gravity',o_d)]:
    a2=act(W,o); d=a2-base
    flip=np.mean(np.sign(a2[:,1:3])!=np.sign(base[:,1:3]),0)
    print(nm,'mean|da|',np.round(np.abs(d).mean(0),3),' sign flip vy,wz',np.round(flip,3))
```