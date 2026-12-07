HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s), so contact displaces them asymmetrically. The policy reads the gripper only through finger 2, so it pins the weak, blocked handle-side finger 1 against the lever during the approach (the main failure) and under-pulls during the hold.

Candidate A1 is saved, and the saved W0/b0 reproduce the input-substitution counterfactual exactly (max difference 8e-16); notes are written and a copy is in /work/best_1. For the required comparison I'll now build a fundamentally different fallback, B, on the original weights: a hand-designed gated jam reflex. One repurposed layer-0 unit detects finger-1 lag, z = -(q1+q2) > 1.2 cm. This is naturally off when the fingers are symmetric and in turning, pulling and holding, where z < 0. One repurposed layer-1 unit relays the detector to the outputs, and its output column commands a fixed 40 mm retreat away from the lever (local -y, mapped to joints through the data-fitted approach Jacobian) plus "open gripper". The repurposed units are the ones with the smallest downstream influence, and their mean contributions go into the next-layer biases. B should match A1's jam relief while leaving all non-jam states nearly untouched; how much it changes elsewhere, compared with A1, will show what each approach costs.

```python
# choose least-influential units
h0o = h0a; h1o = h1a
infl0 = np.linalg.norm(Wor['W1'],axis=0)*h0o.std(0); infl1 = np.linalg.norm(Wor['W2'],axis=0)*h1o.std(0)
k0 = int(np.argmin(infl0)); k1 = int(np.argmin(infl1))
print('k0',k0,'infl',infl0[k0].round(3),'(median',np.median(infl0).round(3),')  k1',k1,'infl',infl1[k1].round(3),'(median',np.median(infl1).round(3),')')
R_jam = np.mean([Rot.from_quat(s[qs]).as_matrix() for s in jam_states],axis=0)
e_world = R_jam @ np.array([0.0,-0.040,0.0])
dq = np.linalg.pinv(Jt.T) @ e_world
a_reflex = np.clip(dq/0.05, -1, 1)
print('reflex arm action', a_reflex.round(2), ' check local cmd mm', (R_jam.T@((0.05*a_reflex)@Jt)*1000).round(1))
def build_B(base, theta=0.012, kappa=200.0, gamma=1.5):
    Wd={k:v.copy() for k,v in base.items()}
    # compensate removal of original contributions by their means
    Wd['b1'] = Wd['b1'] + base['W1'][:,k0]*h0o[:,k0].mean()
    Wd['W1'][:,k0] = 0.0
    Wd['b2'] = Wd['b2'] + base['W2'][:,k1]*h1o[:,k1].mean()
    # detector in layer 0
    Wd['W0'][k0,:]=0.0; Wd['W0'][k0,60]=-kappa*s1; Wd['W0'][k0,61]=-kappa*s2; Wd['b0'][k0]=-kappa*(m1+m2+theta)
    # relay in layer 1
    Wd['W1'][k1,:]=0.0; Wd['W1'][k1,k0]=gamma; Wd['b1'][k1]=gamma
    Wd['W2'][:,k1]=np.concatenate([a_reflex,[-1.0]])
    return Wd
W_B = build_B(Wor)
def jam_report(Wd, label):
    r=[]
    for e,sl in [(7,slice(40,86)),(5,slice(50,250)),(16,slice(39,49)),(9,slice(40,280))]:
        S=Ot[e,sl]; c=cmd_local_batch(S,act(S,Wd)); r.append(f'ep{e}[{c[:,0].mean():+.0f},{c[:,1].mean():+.0f},{c[:,2].mean():+.0f}]')
    print(label,'jam push:', ' '.join(r))
def side_report(Wd,label):
    for nm,Ob,ph in [('train',O,ph_tr),('target',Ot,ph_tg)]:
        X=Ob.reshape(-1,64); p=ph.reshape(-1); a0=act(X,Wor); a1=act(X,Wd)
        print(f'  {label} {nm}: |da_arm| by phase', [round(np.abs(a1[p==k,:7]-a0[p==k,:7]).mean(),4) for k in range(4)], ' a7 sign agree', [round((np.sign(a1[p==k,7])==np.sign(a0[p==k,7])).mean(),3) for k in range(4)])
jam_report(Wor,'orig'); jam_report(W_A1,'A1  '); jam_report(W_B,'B   ')
side_report(W_A1,'A1'); side_report(W_B,'B ')
```