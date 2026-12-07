HYPOTHESIS: The target gripper's ramp is about 3x slower. The policy's "lift mode" is a latch: h1 units 58 and 19 flip from -1 to +1, and 130 and 3 flip from +1 to -1. It is driven mainly by arm joint velocities at the bottom of the grasp dip, and finger closing inhibits it only weakly. In training the flip coincides with finger contact (width about 0.042-0.057). In the target it fires while the fingers are still about 6.3 cm apart.

Run 58 confirms this. The four units switch together, from fully saturated in one state to fully saturated in the other, within one or two steps. In seed 4, the successful target grasp, they never flipped before contact. At the target initiation states, unit 58's pre-activation is about +3.6. Joint_vel provides about 2.2 of that, while the recalibrated finger closing velocity inhibits it by only 0.88.

A targeted, physically justified edit would make the latch read actual finger motion more strongly, so it waits for contact rather than the arm-dynamics cue tuned to the fast gripper. Before editing, I need the pathway. I will find which h0 units carry the closing-velocity inhibition into unit 58, and check whether the same h0 units feed the other latch units (19, 130, 3). I will also check whether those units respond only to closing or are sign-symmetric, which would excite the latch during opening. A few qvel-dominated h0 units feeding all four latch units consistently would give a clean pathway to strengthen. A diffuse or sign-symmetric pathway would make this edit risky.

```python
latch=[58,19,130,3]
sgn=np.array([1,1,-1,-1])   # +1 means unit goes up when lifting
def h0_of(W,obs): return policy_forward(W,obs)[2]
O_i=obs_init.copy()
O_static=O_i.copy(); O_static[:,62]=0; O_static[:,63]=0
O_close=O_i.copy(); O_close[:,62]=-0.0205; O_close[:,63]=0.0205   # typical target closing per finger
h_s=h0_of(Wc,O_static); h_c=h0_of(Wc,O_close)
dh=(h_c-h_s).mean(0)   # change in h0 due to closing
W1c=Wc['W1']
for u_,sg in zip(latch,sgn):
    contrib = W1c[u_]*dh*sg   # signed so negative = inhibits lift
    o_=np.argsort(contrib)
    print('latch unit',u_,'total closing effect (lift-signed)',round(float(contrib.sum()),2),'top inhibiting h0:',[(int(j),round(float(contrib[j]),2)) for j in o_[:6]])
# qvel-dominance of candidate h0 units: |closing column weight| vs norm of other weights (normalised input space)
cand=set()
for u_,sg in zip(latch,sgn):
    contrib=W1c[u_]*dh*sg; cand |= set(np.argsort(contrib)[:6].tolist())
W0c=Wc['W0']
for j in sorted(cand):
    wq=np.abs(W0c[j,62])+np.abs(W0c[j,63]); wo=np.linalg.norm(np.delete(W0c[j],[62,63]))
    # response to opening (sign-symmetry check)
    O_open=O_i.copy(); O_open[:,62]=0.0205; O_open[:,63]=-0.0205
    ho=h0_of(Wc,O_open)[:,j].mean()
    print('h0',j,'|Wq|',round(float(wq),2),'|W_other|',round(float(wo),2),'h static',round(float(h_s[:,j].mean()),2),'closing',round(float(h_c[:,j].mean()),2),'opening',round(float(ho),2),
          'W1 to latch',np.round(W1c[latch,j],2).tolist())
```