import os,numpy as np
from common import load,save_txt,csvout
os.makedirs('outputs',exist_ok=True);names,a=load();X=a[:,1:6];mu=X.mean(0);sd=X.std(0,ddof=1);Z=(X-mu)/sd;r={}
labels_by_k={};cent_by_k={}
for k in range(2,7):
 cent=Z[np.arange(k)* (800//k)].copy()
 while True:
  d=((Z[:,None,:]-cent[None,:,:])**2).sum(2);lab=np.argmin(d,axis=1);new=cent.copy()
  for j in range(k):
   if np.any(lab==j):new[j]=Z[lab==j].mean(0)
  if np.array_equal(lab,labels_by_k.get(k,lab)) and np.allclose(new,cent):break
  labels_by_k[k]=lab.copy();cent=new
 labels_by_k[k]=lab;cent_by_k[k]=cent;r[f'wcss_k{k}']=float(np.sum((Z-cent[lab])**2))
drops=[r[f'wcss_k{k}']-r[f'wcss_k{k+1}'] for k in range(2,6)];r['elbow_k']=next((k for k in (3,4,5) if drops[k-2]<.5*drops[k-3]),5)
lab=labels_by_k[3];means=[]
for j in range(3):
 ix=np.where(lab==j)[0];means.append([chr(65+j),len(ix),float(a[ix,8].mean()),float(a[ix,9].mean()),*X[ix].mean(0)])
means.sort(key=lambda z:z[5]);csvout('outputs/part3_segments.csv',['segment','size','outcome_rate','mean_value','mean_x1','mean_x2','mean_x3','mean_x4','mean_x5'],means)
# Hierarchical linkage implemented from pairwise Euclidean distances over supplied cohort table.
D=np.array([[0,7.9,7.4,2.9,2.9,6.1],[7.9,0,1.4,5.9,5.3,2.0],[7.4,1.4,0,5.8,4.6,1.3],[2.9,5.9,5.8,0,2.8,4.5],[2.9,5.3,4.6,2.8,0,3.4],[6.1,2.0,1.3,4.5,3.4,0]])
rows=[]
for method in ('single','complete','average'):
 clusters=[[f'E{i}'] for i in range(1,7)]
 for step in range(1,6):
  best=None
  for i in range(len(clusters)):
   for j in range(i+1,len(clusters)):
    vals=[D[int(x[1:])-1,int(y[1:])-1] for x in clusters[i] for y in clusters[j]]
    h={'single':min,'complete':max,'average':lambda z:sum(z)/len(z)}[method](vals)
    cand=(h,i,j)
    if best is None or cand<best:best=cand
  h,i,j=best;ca=clusters[i];cb=clusters[j];a1,b1=sorted([ca,cb],key=lambda c:min(int(x[1:]) for x in c));rows.append([method,step,'+'.join(a1),'+'.join(b1),h]);clusters=[c for z,c in enumerate(clusters) if z not in (i,j)]+[ca+cb]
csvout('outputs/part3_hierarchical.csv',['linkage','merge_no','cluster_a','cluster_b','height'],rows)
# PCA
S=Z.T@Z/(len(Z)-1);ev,V=np.linalg.eigh(S);ix=np.argsort(ev)[::-1];ev=ev[ix];V=V[:,ix]
for j in range(5):
 if V[np.argmax(abs(V[:,j])),j]<0:V[:,j]*=-1
P=Z@V;r['eigenvalue_sum']=ev.sum()
for j in range(5):r[f'eigenvalue_{j+1}']=ev[j];r[f'explained_ratio_{j+1}']=ev[j]/ev.sum();r[f'cumulative_ratio_{j+1}']=ev[:j+1].sum()/ev.sum()
for j in range(5):r[f'pc1_loading_X{j+1}']=V[j,0];r[f'pc2_loading_X{j+1}']=V[j,1]
for j in range(3):r[f'row{j+1}_pc1']=P[j,0];r[f'row{j+1}_pc2']=P[j,1]
for j in range(3):r[f'mean_pc1_segment_{chr(65+j)}']=P[lab==j,0].mean()
save_txt('outputs/part3_results.txt',r)
