import os,numpy as np
from common import load,split,fitlog,sigmoid,metrics,save_txt,csvout
os.makedirs('outputs',exist_ok=True);names,a=load();tr,te=split(a);X=a[:,1:8];mu=X[tr].mean(0);sd=X[tr].std(0,ddof=1);Z=(X-mu)/sd;w,b,losses=fitlog(Z[tr],a[tr,8],.1,1000,(1,10,100,1000));p=sigmoid(Z@w+b);r={'train_rows':len(tr),'train_positives':int(a[tr,8].sum()),'test_rows':len(te),'test_positives':int(a[te,8].sum()),'loss_epoch_0':losses[0],'loss_epoch_1':losses[1],'loss_epoch_10':losses[10],'loss_epoch_100':losses[100],'loss_epoch_1000':losses[1000]}
r.update({f'weight_X{i+1}':v for i,v in enumerate(w)});r['bias']=b
for eta in (.01,.1,1.): _,_,ls=fitlog(Z[tr],a[tr,8],eta,200,(200,));r[f'loss_epoch_200_eta_{eta}']=ls[200]
r.update({f'odds_ratio_X{i+1}':np.exp(v) for i,v in enumerate(w)})
def bce(y,p):p=np.clip(p,1e-12,1-1e-12);return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
r['test_bce']=bce(a[te,8],p[te]);
for t in (.5,.3):
 m=metrics(a[te,8],p[te]>=t);r.update({f'tau_{t}_{k}':v for k,v in m.items()})
r['blind_accuracy']=float(np.mean(a[te,8]==0));rows=[]
for t in np.arange(.1,1,.1):
 m=metrics(a[te,8],p[te]>=t);rows.append([round(t,1),m['tp'],m['fp'],m['tn'],m['fn'],m['recall'],1-m['specificity']])
csvout('outputs/part2_thresholds.csv',['tau','tp','fp','tn','fn','tpr','fpr'],rows)
# KNN with deterministic stable neighbor ordering and 5-fold CV
cv=[]
for k in range(1,22,2):
 scores=[]
 for fold in range(5):
  va=np.arange(len(tr))%5==fold;ref=~va;pred=[]
  for q in np.where(va)[0]:
   d=np.sum((Z[tr[ref]]-Z[tr[q]])**2,axis=1);ix=np.argsort(d,kind='stable')[:k];pred.append(np.sum(a[tr[ref][ix],8])>=(k+1)//2)
  scores.append(metrics(a[tr[va],8],pred)['f1'])
 cv.append([k,float(np.mean(scores))])
best=min(cv,key=lambda q:(-q[1],q[0]))[0];r['knn_best_k']=best
pred=[]
for q in te:
 d=np.sum((Z[tr]-Z[q])**2,axis=1);ix=np.argsort(d,kind='stable')[:best];pred.append(np.sum(a[tr[ix],8])>=(best+1)//2)
r.update({f'knn_{k}':v for k,v in metrics(a[te,8],pred).items()});csvout('outputs/part2_knn_cv.csv',['K','mean_cv_f1'],cv)
cost=lambda y,pr:50*np.sum((pr==1)&(y==0))+400*np.sum((pr==0)&(y==1))
candidates=[(cost(a[tr,8],p[tr]>=t),t) for t in np.arange(.05,.951,.05)];ct,tau=min(candidates);r.update({'cost_tau':tau,'cost_train_at_tau':ct,'cost_test_at_tau':cost(a[te,8],p[te]>=tau),'cost_test_at_0.5':cost(a[te,8],p[te]>=.5),'cost_test_flag_nobody':400*np.sum(a[te,8])})
save_txt('outputs/part2_results.txt',r)
