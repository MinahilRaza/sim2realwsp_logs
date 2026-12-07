HYPOTHESIS: The target carton is about 3.7 cm shorter, with its top near 0.925 m. The policy grasps with a learned "dip and close" whose trigger and depth are set by the arm's absolute height, mainly from the joint inputs, so in the target its dip bottom (≈0.936 m) is at or above the carton top and the fingers close on air or on the thin gable.

The training approach confirms the dip. The hand creeps down at about 0.7 mm/step and then, as the grip command flips to close (hand ≈0.95 m, 6.8 cm above the carton centre), plunges about 1.3 cm. It reverses as the fingers close, so the grasp lands 5.7-6.0 cm above the centre (0.936 m absolute). That depth is right for the 16 cm carton but above the target carton's top. The fix I'm considering is an input re-mapping derived from the physical difference: the policy perceives the hand Δ ≈ 3.7 cm higher and the carton centre 1.84 cm higher. That maps the short-carton world onto the training world, with the finger-to-top relation and the carton-bottom absolute height identical. Its learned grasp, lift, carry and place would then all transfer. To implement it in b0/W0 I need the joint-space direction for "hand up, orientation fixed" and how much it varies over grasp, carry and place configurations, plus how constant R^T ẑ is. If Δq is nearly constant across the grasp configurations, a bias shift is justified; if it varies a lot, I'll need a q-dependent (linear) correction.

```python
def jac6(q, eps=1e-5):
    T0=fk_flange(q); p0=fk_eef(q); J=np.zeros((6,7))
    for i in range(7):
        dq=np.zeros(7); dq[i]=eps
        T1=fk_flange(q+dq); J[:3,i]=(fk_eef(q+dq)-p0)/eps
        dR=T1[:3,:3]@T0[:3,:3].T; J[3:,i]=Rot.from_matrix(dR).as_rotvec()/eps
    return J
def dq_up(q, dz=0.01):
    J=jac6(q); return np.linalg.lstsq(J, np.r_[0,0,dz,0,0,0], rcond=None)[0]
# configurations: grasp (first close), carry (carry first step), place (place first step)
def cfgs(d, col):
    out=[]
    for e in range(d['obs'].shape[0]):
        t=d['phase_first_step'][e,col]
        if t>0: out.append(d['obs'][e,t,14:21])
    return np.array(out)
Qg=np.array([tr['obs'][e,t,14:21] for e,t,r in wtr if r==0])
Qc=cfgs(tr,3); Qp=cfgs(tr,4)
for name,Q in [('grasp',Qg),('carry',Qc),('place',Qp)]:
    D=np.array([dq_up(q) for q in Q])
    print(name, len(Q), 'dq per +1cm mean', np.round(D.mean(0),4), 'sd', np.round(D.std(0),4))
# R^T z distribution
R=Rot.from_quat(tr['obs'][:,:,52:56].reshape(-1,4)).as_matrix()
rz=np.einsum('nji,j->ni',R,np.array([0,0,1.]))
print('R^T z mean',rz.mean(0).round(3),'sd',rz.std(0).round(3), 'min z comp', rz[:,2].max())
```