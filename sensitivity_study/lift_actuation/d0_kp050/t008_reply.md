HYPOTHESIS: Halved joint stiffness (kp 50 to about 25) slows the arm by sqrt(2) while the gripper is unchanged; the network sees slower, differently-scaled velocity and acceleration inputs and closes the gripper about 4-7 mm too high, and the arm then sinks less while the fingers close, so the grasp is too high on the cube.

Training: acc = 2.80 a - 18.5 v; target: 1.31 a - 11.9 v (R2 0.94-0.999 for the fast joints; joint 6 is noisier). So the training-equivalent inputs are v_eq = sqrt(2) v and acc_eq = 2.14 acc - 0.73 v (from c_a ratio and c_v), and the steady descent data agree in direction (acc -0.062 vs -0.172, velocity 0.113 vs 0.159). The gripper command depends on joint 1 and joint 2 velocities and on the acceleration group, so the two corrections partly oppose each other for the closing time. I will validate this mapping: take training descent states, convert them to what the target would show (divide velocities and invert the acc map), run the original policy, and check whether it crosses to closing at about 23 mm as actually recorded in the target. Then I will apply the calibration as a W0/b0 input edit in the code, and measure its effect on the crossing height, the arm actions, and the gripper-only bias alternative.

```python
m_=np.asarray(NORM['obs_mean'],dtype=float); sd_=np.sqrt(np.asarray(NORM['obs_var'],dtype=float)+float(np.asarray(NORM['epsilon'])))
ja=range(7)
iv=np.arange(31,38); ia=np.arange(38,45)
R_acc=2.80/1.31; Q_v=s2*(-18.5)-R_acc*(-11.9); print('R_acc %.3f Q_v %.3f'%(R_acc,Q_v))
def to_target_like(o):   # training-state obs -> what target would observe at the same kinematic phase
    o=np.array(o,dtype=float).copy(); v=o[...,iv]; ac=o[...,ia]
    vt=v/s2
    # train: ac = R*acc_tg + Q*v_tg  => acc_tg = (ac - Q*vt)/R
    o[...,ia]=(ac-Q_v*vt)/R_acc; o[...,iv]=vt
    return o
def W0_calibrated(W0,b0,kv=s2,r=R_acc,q=Q_v,use_acc=True):
    W0=W0.astype(float).copy(); b0=b0.astype(float).copy(); O=W0.copy()
    for jj in range(7):
        v,a_=iv[jj],ia[jj]
        # x_v -> kv * raw scaling ; offsets via means
        W0[:,v]=O[:,v]*kv; b0+=O[:,v]*(kv-1)*m_[v]/sd_[v]
        if use_acc:
            W0[:,a_]=O[:,a_]*r; b0+=O[:,a_]*((r-1)*m_[a_]+q*m_[v])/sd_[a_]
            W0[:,v]+=O[:,a_]*q*sd_[v]/sd_[a_]
    return W0,b0
def run(Wd,o): return np.array([policy_act(Wd,x[None])[0] for x in o])
def mk(**kw):
    Wd={n:np.array(load_original(n),dtype=float) for n in NAMES}
    if kw.get('cal'): Wd['W0'],Wd['b0']=W0_calibrated(Wd['W0'],Wd['b0'],use_acc=kw.get('acc',True))
    if kw.get('g'): 
        Wd['W2'][:7]*=kw['g']; Wd['b2'][:7]*=kw['g']
    if kw.get('b7'): Wd['b2'][7]+=kw['b7']
    return Wd
# validation: sanity that edit equals counterfactual input mapping
p=tg['obs'][3][114:118]
inp=p.copy().astype(float); inp[:,iv]*=s2; inp[:,ia]=R_acc*p[:,ia]+Q_v*p[:,iv]
a1_=run(mk(cal=True),p); a2_=run(W,inp); print('edit vs input-map action diff',np.abs(a1_-a2_).max())
# crossing height: for each training episode, on steps before close, convert to target-like and find where a7 crosses 0 as function of relz; fit line of a7 vs relz over 6 steps before
def crossing(Wd, obs_seq, relz):
    a7=run(Wd,obs_seq)[:,7]
    # linear extrapolation of last 5 points
    c=np.polyfit(relz[-5:],a7[-5:],1); return -c[1]/c[0], a7
def desc_seq(d,e,C):
    t=int(C[e][0]); k=slice(max(t-12,0),t+1); o=d['obs'][e][k]; return o, o[:,47]-o[:,2]
res={}
for lab,Wd,src in (('orig on real target','orig','tg'),('orig on converted train','orig','trc'),('orig on real train','orig','tr')):
    Wd=W
    h=[]
    if src=='tg':
        for e in range(20):
            o,rz=desc_seq(tg,e,ctg); h.append(crossing(Wd,o,rz)[0])
    else:
        for e in range(100):
            o,rz=desc_seq(tr,e,ctr)
            if src=='trc': o=to_target_like(o)
            h.append(crossing(Wd,o,rz)[0])
    print(lab,'median crossing relz %.4f  (10-90%%: %.4f..%.4f)'%(np.median(h),np.percentile(h,10),np.percentile(h,90)))
for lab,Wd in (('calibrated v+acc',mk(cal=True)),('calibrated v only',mk(cal=True,acc=False)),('b7 -0.1',mk(b7=-.1)),('cal + b7 -.1',mk(cal=True,b7=-.1))):
    h=[crossing(Wd,to_target_like(desc_seq(tr,e,ctr)[0]),desc_seq(tr,e,ctr)[1])[0] for e in range(100)]
    h2=[crossing(Wd,*(desc_seq(tg,e,ctg)))[0] for e in range(20)]
    print(lab,'converted train crossing median %.4f | real target descents crossing median %.4f'%(np.median(h),np.median(h2)))
```