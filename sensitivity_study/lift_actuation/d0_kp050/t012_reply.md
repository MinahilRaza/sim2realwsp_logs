HYPOTHESIS: Halved joint stiffness (kp about 25) halves the torque per action and slows the arm by sqrt(2): the wrist joints stall out of pose and the arm sinks less during the closing, so the fingers grasp the cube's top edge; restoring the per-step action response (gain about 1.8) and delaying the closing should fix it.

The gain 1.8 is special: with the closed-loop radius it reproduces training almost exactly (descent median 1.08 vs 1.09, hold 1.24 vs 1.28; gain 2 overshoots to 1.21/1.39), and 1.8 is also the fitted per-step beta ratio 0.0878/0.0487 = 1.80. So the gain is set by the fitted dynamics and confirmed by the stability match, not tuned to episodes. After the closing command the raw actions stay above 1 for several steps, and gain 1.8 keeps joint 3 near 1 for about two more steps, giving only about 1-1.5 mm more sink, so a small extra delay of the closing is still needed. I will compare the two ways to delay it: a plain gripper-row bias (changes the hold phase too) versus a velocity-only input scaling by sqrt(2) (zero effect when the arm is not moving), by stability, by crossing height on real target descents and on converted training ones, and by the change of the gripper command in the hold phase. The velocity input scaling is worth using only if it stays stable and delays the closing by about 2-3 mm.

```python
def vcal_only(W0,b0,k=s2):
    W0=W0.astype(float).copy(); b0=b0.astype(float).copy(); O=W0.copy()
    for v in iv:
        W0[:,v]=O[:,v]*k; b0+=O[:,v]*(k-1)*m_[v]/sd_[v]
    return W0,b0
def mk2(g=1.0,kv=None,b7=0.0):
    Wd={n:np.array(load_original(n),dtype=float) for n in NAMES}
    if kv: Wd['W0'],Wd['b0']=vcal_only(Wd['W0'],Wd['b0'],kv)
    Wd['W2'][:7]*=g; Wd['b2'][:7]*=g; Wd['b2'][7]+=b7
    return Wd
sts_d=states(tr,25,'descent'); sts_h=states(tr,25,'hold')
for lab,Wd in (('g1.8',mk2(1.8)),('g1.8 vscale',mk2(1.8,s2)),('g1.41 vscale',mk2(1.41,s2)),('g1.0 vscale',mk2(1.0,s2))):
    r1=[closed_loop(Wd,o,25)[0] for o in sts_d]; r2=[closed_loop(Wd,o,25)[0] for o in sts_h]
    print(lab,'descent median %.3f 90%% %.3f | hold median %.3f 90%% %.3f'%(np.median(r1),np.percentile(r1,90),np.median(r2),np.percentile(r2,90)))
# crossing heights
def med_cross(Wd):
    h=[crossing(Wd,to_target_like(desc_seq(tr,e,ctr)[0]),desc_seq(tr,e,ctr)[1])[0] for e in range(100)]
    h2=[crossing(Wd,*(desc_seq(tg,e,ctg)))[0] for e in range(20)]
    return np.median(h),np.median(h2)
for lab,Wd in (('orig',mk2()),('g1.8',mk2(1.8)),('g1.8 + vscale',mk2(1.8,s2)),('g1.8 + b7 -.1',mk2(1.8,b7=-.1)),('g1.8+vscale+b7 -.1',mk2(1.8,s2,-.1)),('g1.8 + b7 -.15',mk2(1.8,b7=-.15))):
    a,b=med_cross(Wd)
    print('%-20s crossing relz: converted train %.4f  real target %.4f'%(lab,a,b))
# hold phase impact of b7 and of vscale
Vh=hold_a7(tr); Vt=hold_a7(tg)
print('hold a7<0 frac train now %.3f, with -.1: %.3f | target now %.3f, with -.1: %.3f'%((Vh<0).mean(),(Vh<.1).mean(),(Vt<0).mean(),(Vt<.1).mean()))
# action change sizes for vscale in all recorded states, by phase (max |arm action change|)
def phase_diff(Wd,d,label):
    out=[]
    for e in range(len(d['obs'])):
        for t in range(0,500,5):
            o=d['obs'][e][t]; lift=o[2]-d['obs'][e][0,2]
            ph='lifted' if lift>.015 else ('near' if np.linalg.norm(o[F['gripper_to_cube_pos']])<.08 else 'approach')
            da=(policy_act(Wd,o[None].astype(float))-policy_act(W,o[None].astype(float)))[0]
            out.append((ph,np.abs(da[:7]).max(),abs(da[7])))
    df=pd.DataFrame(out,columns=['phase','arm','grip']); print(label, df.groupby('phase')[['arm','grip']].mean().round(3).to_dict())
phase_diff(mk2(1.0,s2),tr,'vscale only: train')
phase_diff(mk2(1.0,s2),tg,'vscale only: target')
```