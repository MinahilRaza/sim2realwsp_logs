HYPOTHESIS: A 3-step action delay plus a 1.22 times stronger arm response destabilise the lateral/yaw feedback of the policy (joints 0, 2, 4, 6). The resulting limit cycle also lengthens the negative runs of the sign-integrating gripper command, so the cube is missed or released.

The edit is saved and is what I intended: only W2 and b2 rows changed, a7 is identical on every recorded state, and the fraction of saturated arm actions falls to 0 to 2% (7% in train far). The held and near arm directions stay within cosine 0.94 to 0.97 of the original. One number does not fit my picture: on training far states the eef direction cosine is only 0.68 (10th percentile 0.38). My checks covered lateral alignment and the projected speed along the original direction, but neither covers a change of direction in the vertical plane. It must come from clipping: joint 1 is at raw 2 and higher and still sits near 1 after scaling by 0.425, while joints 3 and 5 are unsaturated and drop to 0.425, so the x and z rates no longer keep the original ratio. If z descends faster relative to x than before, the hand can come down on the cube or next to it before x is aligned. That would be a failure my time estimate does not show.

I measure it directly and do not assume it. For training far states, grouped by height above the cube, I print the mean eef velocity per axis for the original and the edited policy, with both speeds relative to the remaining error, and the vertical-plane closed-loop time constants against the descent time. I also test whether the cosine loss comes from joint 1 alone by recomputing it with row 1 unclipped. The check fails if the x error, relative to z, is closed at a clearly slower rate than in the original at heights below about 10 cm. If it fails, B needs a change in row 1 or the edit goes back to uniform scaling.

```python
def vel(W,X,cl=True):
    r=raw(W,X)[:,:7]; return (np.clip(r,-1,1) if cl else r)@J.T
X=np.concatenate([tr['obs'][e][fa_(tr['obs'][e])] for e in range(100) if tr['success'][e]]); h=-X[:,9]; hb=[(0.15,0.3),(0.1,0.15),(0.07,0.1),(0.05,0.07)]
print('height above cube (m): |gtc| x/y, mean eef velocity (x,y,z) orig | edited | edited unclipped-row1 | ratio |vx|/|vz| orig/new')
Wn=rowscale(0.175,0.425)
def unclipped1(X):
    r=raw(Wn,X)[:,:7].copy(); r0=np.clip(raw(P,X)[:,:7],-1,1); out=np.clip(r,-1,1); out[:,1]=0.425*r0[:,1]; return out@J.T   # row 1 scaled after the clip, the direction-preserving reference
for lo,hi in hb:
    m=(h>=lo)&(h<hi); v0=vel(P,X[m]); v1=1.22*vel(Wn,X[m]); vr=1.22*unclipped1(X[m]); c=lambda a,b:np.round(np.median((a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-9)),3)
    print((lo,hi),'n',int(m.sum()),'| gtc x,y',np.round(np.abs(X[m][:,7:9]).mean(0),3),'| orig',np.round(v0.mean(0),3),'| new',np.round(v1.mean(0),3),'| ref',np.round(vr.mean(0),3),'| |vx|/|vz| orig',np.round(np.abs(v0[:,0]).mean()/np.abs(v0[:,2]).mean(),2),'new',np.round(np.abs(v1[:,0]).mean()/np.abs(v1[:,2]).mean(),2),'| cos(orig,new)',c(v0,v1),'cos(orig,ref)',c(v0,vr))
# does x close before z? rate toward target for x error: v_x * sign(gtc_x) / |gtc_x|; z rate: v_z * -1 / h
for lo,hi in hb:
    m=(h>=lo)&(h<hi); v0=vel(P,X[m]); v1=1.22*vel(Wn,X[m]); gx=X[m][:,7]; gz=h[m]
    rx0=(v0[:,0]*np.sign(gx)/(np.abs(gx)+5e-3)).mean(); rx1=(v1[:,0]*np.sign(gx)/(np.abs(gx)+5e-3)).mean(); rz0=(-v0[:,2]/gz).mean(); rz1=(-v1[:,2]/gz).mean()
    print('   rate (1/rad-unit) toward cube: x orig/new',np.round(rx0,2),np.round(rx1,2),' z orig/new',np.round(rz0,2),np.round(rz1,2),' x/z ratio orig',np.round(rx0/rz0,2),'new',np.round(rx1/rz1,2))
def modes_g(W,ob,C,AC,d,ids):
    Kq,Kv,Ka=K_raw(W,ob); out=[]
    for i in range(len(ob)):
        S=np.zeros((7,7)); S[ids,ids]=1; w=np.abs(np.linalg.eigvals(closed3(S@Kq[i],S@Kv[i],S@Ka[i],C,AC,d))); w=w[(w<0.9995)&(w>0.3)]; x=np.sort(-1/np.log(w))[::-1][:3]; out.append(np.pad(x,(0,3-len(x)),constant_values=np.nan))
    return np.nanmedian(np.array(out),0)
print('vertical-plane slow time constants (steps): B target',np.round(modes_g(Wn,SS['train far'],ctg,acc_tg,3,SAG),1),' original train',np.round(modes_g(P,SS['train far'],ctr,acc_tr,0,SAG),1))
print('row-1 raw |out| on far states: 10/50/90 pct',np.round(np.percentile(np.abs(raw(P,X)[:,1]),[10,50,90]),2),'frac |raw|>1',np.round((np.abs(raw(P,X)[:,1])>1).mean(),2))
```