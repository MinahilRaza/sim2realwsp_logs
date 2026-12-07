HYPOTHESIS: The 1.75× margin is safe. The predicted target hold eef z is 0.862–0.866, inside the training hold distribution (median 0.863, 95th percentile 0.873), and the predicted train-environment hold of 0.871–0.875 is at the 95th–97th percentile of the training range. In the typical episodes the extra margin moves the hold by only 1–1.5 mm, but it brings the weak-gate wide-grip episodes (1, 10, 15) up to the nominal add.

I will build the final E2 from the saved 1.5× version in /work/best_1 so the block is idempotent. The unit-125 output delta is scaled by 7/6, and b0 (E1) is left as it is. After saving I verify four things. The tensors differ from the original only in b0, W2 column 125 and b2. The gripper row is untouched. The hold add rises by 7/6. The per-episode predicted z margin for episodes 1, 10 and 15 improves. Then I copy it to /work/best_2.

```python
import shutil, os
b1_W2=np.load('/work/best_1/W2.npy'); b1_b2=np.load('/work/best_1/b2.npy'); b1_b0=np.load('/work/best_1/b0.npy')
W2o=load_original('W2'); b2o=load_original('b2')
dW=b1_W2-W2o; db=b1_b2-b2o
assert np.allclose(dW[:, [i for i in range(256) if i!=125]],0) and np.allclose(dW[:,125],db)   # E2 is only col 125 + equal bias
scale=7/6
W2n=W2o.copy(); W2n[:,125]+=dW[:,125]*scale
b2n=b2o+db*scale
save_edit('W2',W2n.astype(W2o.dtype)); save_edit('b2',b2n.astype(b2o.dtype)); save_edit('b0',b1_b0.astype(load_original('b0').dtype))
print('edited:',edited())
print('col125 delta:',np.round(W2n[:,125]-W2o[:,125],4),' b2 delta:',np.round(b2n-b2o,4),' gripper row untouched:',np.allclose(W2n[7],W2o[7]) and b2n[7]==b2o[7])
Wf={n:load(n) for n in NAMES}
for nm,O,m,Jm in (('target',Otg,mtg,Jtg),('train',Otr,mtr,Jtr)):
    add=0.05*np.einsum('etj,etj->et',Jm[...,2,:],(acts(Wf,O)-acts(Wo,O))[...,:7])*1000
    print(nm,'hold mean commanded z add (mm/step):',round(add[m].mean(),3))
# per-episode predicted margins for the weak-gate episodes
addt=0.05*np.einsum('etj,etj->et',Jtg[...,2,:],(acts(Wf,Otg)-acts(Wo,Otg))[...,:7])*1000
for e in (1,10,15):
    a=addt[e,-100:].mean(); print(f'ep{e}: add {a:.2f} mm/step; predicted z_final k=0.52: {Otg[e,-1,2]+a/0.52/1000:.4f}  k=0.8: {Otg[e,-1,2]+a/0.8/1000:.4f}')
os.makedirs('/work/best_2',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f),'/work/best_2/'+f)
print(os.listdir('/work/best_2'))
```