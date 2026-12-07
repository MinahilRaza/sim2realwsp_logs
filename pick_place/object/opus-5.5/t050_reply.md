HYPOTHESIS: The carton is about 3.6 cm shorter (top at about 0.925 m instead of 0.961 m). The policy times its descent and gripper close from proprioception (joint-space hand height), so it closes at about the training height, which for the shorter carton is at the top edge.

A constant joint offset dq = 3.6 × [−0.0018, −0.028, 0.0019, −0.0144, −0.001, −0.0135, −0.0007] rad raises the grip site by 3.55 ± 0.34 cm with under 1° rotation across all training grasp configurations. So "perceive the hand 3.6 cm higher" can be represented by a constant input remap: joint_pos + dq, a rotation of the cos/sin pairs, eef_pos z + 3.6 cm. I will also perceive the carton centre 1.85 cm higher, so that the perceived carton is a training carton whose top coincides with the real top. Before editing weights, I will test this remap counterfactually on recorded observations. The gripper command and descent speed as a function of depth below the carton top, (top − eef_z), should match training in target pre-grasp frames under the remap, and should be shifted without it. A match would support fix A; no shift would refute it.

```python
DZ_H=0.036; DZ_M=0.0185
DQC=dq_mn.mean(0)*DZ_H/0.01
def remap(obs, dq=DQC, dzh=DZ_H, dzm=DZ_M):
    o=obs.copy(); sh=o.shape; o=o.reshape(-1,64)
    q=o[:,14:21]+dq
    o[:,14:21]=q
    c,s=o[:,21:28].copy(),o[:,28:35].copy()
    o[:,21:28]=c*np.cos(dq)-s*np.sin(dq); o[:,28:35]=s*np.cos(dq)+c*np.sin(dq)
    o[:,51]+=dzh; o[:,9]+=dzm
    R=Rr.from_quat(o[:,52:56]).as_matrix()
    first=np.all(o[:,0:3]==0,axis=1)
    o[:,0:3]+=np.einsum('nji,j->ni',R,np.array([0,0,dzm-dzh]))
    o[first,0:3]=0
    return o.reshape(sh)
def approach_frames(D, tmax=160):
    O=D['obs']; F=[]
    for i in range(O.shape[0]):
        g=D['phase_first_step'][i,1]; g=g if g>0 else tmax
        for t in range(40,min(g+1,tmax)):
            o=O[i,t]
            if np.linalg.norm(o[49:51]-o[7:9])<0.03 and o[60]>0.03 and tilt(o[10:14][None])[0]<5: F.append(o)
    return np.array(F)
Ftr=approach_frames(tr); Ftg=approach_frames(tg)
print('frames',len(Ftr),len(Ftg))
def binned(F, top, obsfun):
    o=obsfun(F); a=policy_act(W,o); v=(0.05*a[:,:7])@Jm[:7,:]+Jm[7]
    depth=top-F[:,51]  # depth of grip site below carton top (actual)
    bins=np.arange(-0.04,0.06,0.01); out=[]
    for b0 in bins:
        m=(depth>=b0)&(depth<b0+0.01)
        out.append((b0,m.sum(),a[m,7].mean() if m.sum() else np.nan,(a[m,7]>0).mean() if m.sum() else np.nan, v[m,2].mean()*1000 if m.sum() else np.nan))
    return np.array(out)
ident=lambda x:x
TOP_TR=0.8809+0.081; TOP_TG=0.8624+0.062
print('depth_bin  n  grip_mean frac_close vz(mm/step)')
print('TRAIN original\n',binned(Ftr,TOP_TR,ident).round(3))
print('TARGET original\n',binned(Ftg,TOP_TG,ident).round(3))
print('TARGET remapped\n',binned(Ftg,TOP_TG,remap).round(3))
```