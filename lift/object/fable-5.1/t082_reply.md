HYPOTHESIS: The target cubes are ~0.25 cm larger per half-side and ~1.6x heavier, so (1) wider/asymmetric finger readings while holding feed an untrained common-mode finger direction that suppresses the lift command and, together with the heavier payload and lower hang of the cube, lets the held cube sag below 0.84 m, and (2) the policy's deterministic lateral offset along the finger axis (up to ~1.5 cm) that an 8 cm opening tolerated for 4.2 cm cubes now causes top collisions for 4.9 cm rotated cubes.

The recovery check passed: on all recorded re-open segments after a missed/colliding grasp (target eps 2, 6, 16, 18; training failures), F outputs a7<0 on 83-100% of the steps and the sign-integrated gripper command over the first 40 steps is -40 everywhere except train ep 57 (-24, in the early approach window, the recorded-trajectory artefact already analysed in run 78: F's lateral position differs from the recorded one). So the gate going negative on empty-closed fingers does not break re-opening. Before finalising I want two compact summaries for the report: (a) per-phase action deltas of F vs original on train and target plus hidden saturation / output clipping statistics, to rule out pathologies, and (b) a re-check of hover lateral stability under F (vy proxy vs lateral arm displacement while holding), which must stay negative-slope (restoring) with equilibrium within ~0.5 cm; if both hold, F is the final edit and I will update the notes.

```python
# data Jacobian (model of the data): d eef_pos ~ J dq, fitted on hover states of training rollouts
ho_tr = halfopen(otr); hold_tr = (ho_tr < 0.03) & (otr[...,2] > 0.83)
dq = (otr[:,1:,10:17]-otr[:,:-1,10:17])[hold_tr[:,:-1]]; de = (otr[:,1:,45:48]-otr[:,:-1,45:48])[hold_tr[:,:-1]]
J = np.linalg.lstsq(dq, de, rcond=None)[0].T   # (3,7)
print('J fit resid rms', np.sqrt(((dq@J.T-de)**2).mean()), 'de rms', np.sqrt((de**2).mean()))
def phase(o, a):
    ho = halfopen(o); cz = o[...,2]; dz = o[...,9]
    ph = np.full(o.shape[:2], 'other', dtype=object)
    ph[(ho>0.035)&(cz<0.83)&(np.abs(dz)>0.03)] = 'reach'
    ph[(ho>0.035)&(cz<0.83)&(np.abs(dz)<=0.03)] = 'descent'
    ph[(a[...,7]>0)&(ho<=0.035)&(ho>0.021)&(cz<0.83)] = 'closing'
    ph[(ho<0.03)&(cz>0.83)] = 'hover'
    return ph
for name,o,a in [('train',otr,atr),('target',otg,atg)]:
    ph = phase(o,a)
    Ao, Af = acts(W_orig,o), acts(W_b3,o)
    xo = normalize(o.reshape(-1,60)); _,p0,h0o,_,h1o,outo = policy_forward(W_orig, o.reshape(-1,60)); _,p0f,h0f,_,h1f,outf = policy_forward(W_b3, o.reshape(-1,60))
    print(f'{name}: |h0|>0.99 frac orig {(np.abs(h0o)>0.99).mean():.3f} F {(np.abs(h0f)>0.99).mean():.3f}; |h1|>0.99 {(np.abs(h1o)>0.99).mean():.3f}/{(np.abs(h1f)>0.99).mean():.3f}; out clipped {(np.abs(outo)>1).mean():.3f}/{(np.abs(outf)>1).mean():.3f}; joint2 |a|>=1 {(np.abs(Ao[...,1])>=1).mean():.3f}/{(np.abs(Af[...,1])>=1).mean():.3f}')
    for p in ['reach','descent','closing','hover','other']:
        m = ph==p
        if m.sum()==0: continue
        da = Af[m]-Ao[m]
        vzo = (0.05*Ao[m][:,:7])@J[2]; vzf = (0.05*Af[m][:,:7])@J[2]; vyo = (0.05*Ao[m][:,:7])@J[1]; vyf = (0.05*Af[m][:,:7])@J[1]
        print(f'  {p:8s} n={m.sum():6d} mean|da| joints {np.abs(da[:,:7]).mean():.3f} a7 {np.abs(da[:,7]).mean():.3f} | vz proxy {vzo.mean():+.5f}->{vzf.mean():+.5f} | vy {vyo.mean():+.5f}->{vyf.mean():+.5f} | a7 mean {Ao[m][:,7].mean():+.2f}->{Af[m][:,7].mean():+.2f}')
# hover lateral stability: displace arm+cube by dy along y (eef_y, cube_y, joints via J+), g2c unchanged
Jp = np.linalg.pinv(J)
def shift_hold(o, dy):
    o2 = o.copy(); o2[...,1]+=dy; o2[...,46]+=dy
    dqv = Jp@np.array([0,dy,0]); o2[...,10:17]+=dqv; o2[...,17:24]=np.cos(o2[...,10:17]); o2[...,24:31]=np.sin(o2[...,10:17])
    return o2
for name,o,a in [('train',otr,atr),('target',otg,atg)]:
    ph = phase(o,a); H = o[ph=='hover'][::5]
    row = []
    for dy in [-0.03,-0.02,-0.01,0,0.01,0.02,0.03]:
        H2 = shift_hold(H, dy)
        vo = (0.05*policy_act(W_orig,H2)[:,:7])@J[1]; vf = (0.05*policy_act(W_b3,H2)[:,:7])@J[1]
        row.append(f'{dy*100:+.0f}cm: {vo.mean():+.4f}/{vf.mean():+.4f}')
    print(name, 'hover vy proxy (orig/F) vs arm+cube y displacement:', ' | '.join(row))
```