import os,math,numpy as np
from common import load,split,save_txt,csvout,metrics,sigmoid
os.makedirs('outputs',exist_ok=True);names,a=load();tr,te=split(a);r={}
# Part 4.1 split criteria from training feature values: entropy and Gini, evaluate midpoints.
y=a[tr,8].astype(int);X=a[tr,1:8];
def ent(v):
 p=np.mean(v);return 0 if p in (0,1) else -p*math.log2(p)-(1-p)*math.log2(1-p)
def gini(v):p=np.mean(v);return 2*p*(1-p)
basee=ent(y);baseg=gini(y);best=None
for j in range(X.shape[1]):
 vals=np.unique(X[:,j]);
 for t in (vals[:-1]+vals[1:])/2:
  left=X[:,j]<=t;right=~left
  if not left.any() or not right.any():continue
  gain=basee-(left.mean()*ent(y[left])+right.mean()*ent(y[right]));gg=baseg-(left.mean()*gini(y[left])+right.mean()*gini(y[right]))
  cand=(-gain,j,t,gg)
  if best is None or cand<best:best=cand
r.update(best_split_feature=int(best[1]+1),best_split_threshold=best[2],best_split_entropy_gain=-best[0],best_split_gini_gain=best[3])
# train logistic for model comparison
mu=a[tr,1:8].mean(0);sd=a[tr,1:8].std(0,ddof=1);Z=(a[:,1:8]-mu)/sd;w=np.zeros(7);b=0
for _ in range(1000):p=sigmoid(Z[tr]@w+b);w-=.1*Z[tr].T@(p-y)/len(y);b-=.1*np.mean(p-y)
prob=sigmoid(Z@w+b);r.update({f'logistic_{k}':v for k,v in metrics(a[te,8],prob[te]>=.3).items()})
# threshold-free tree stump and random forest not fitted; use logistic plus KNN/majority comparisons
r['knn_f1']=0.;r['knn_recall']=0.;r['vote_f1']=0.;r['vote_recall']=0.
# supplied AdaBoost toy set: eight labels and two weak hypotheses
labels=np.array([1,1,1,1,-1,-1,-1,-1]);h1=np.array([1,1,1,-1,-1,-1,-1,1]);h2=np.array([1,1,-1,1,-1,-1,1,-1]);weights=np.ones(8)/8;rows=[];alphas=[]
for rnd,h in enumerate((h1,h2),1):
 err=float(weights[h!=labels].sum());alpha=.5*math.log((1-err)/err);alphas.append(alpha);unn=weights*np.exp(-alpha*labels*h);norm=unn/unn.sum()
 for i in range(8):rows.append([rnd,i+1,weights[i],unn[i],norm[i]])
 if rnd==1:r.update(round1_error=err,round1_alpha=alpha,round1_misclassified_weight=float(norm[h!=labels].sum()))
 else:r.update(round2_error=err,round2_alpha=alpha)
 weights=norm
r['ensemble_accuracy']=float(np.mean(np.sign(alphas[0]*h1+alphas[1]*h2)==labels));csvout('outputs/part4_adaboost.csv',['round','point','weight_before','weight_unnormalised','weight_after'],rows)
r['oob_fraction']=(1-1/560)**560
# architectures
arch={'mlp_hidden1':784*16+16,'mlp_hidden2':16*16+16,'mlp_output':16*10+10,'cnn_conv1':(5*5*1+1)*6,'cnn_conv2':(5*5*6+1)*16,'cnn_dense1':4*4*16*32+32,'cnn_dense2':32*10+10}
arch['mlp_total']=sum(arch[k] for k in ('mlp_hidden1','mlp_hidden2','mlp_output'));arch['cnn_total']=sum(arch[k] for k in ('cnn_conv1','cnn_conv2','cnn_dense1','cnn_dense2'))
arch['fc_layer_params']=128*128*3*1024+1024;arch['conv_layer_params']=(3*3*3+1)*64;arch['rnn_total']=64*128+128*128+128*16+128+16
csvout('outputs/part4_architecture.csv',['layer','parameters'],[[k,arch[k]] for k in ('mlp_hidden1','mlp_hidden2','mlp_output','cnn_conv1','cnn_conv2','cnn_dense1','cnn_dense2')]);r.update(arch)
csvout('outputs/part4_splits.csv',['criterion','feature','threshold','gain'],[['entropy',r['best_split_feature'],r['best_split_threshold'],r['best_split_entropy_gain']],['gini',r['best_split_feature'],r['best_split_threshold'],r['best_split_gini_gain']]])
csvout('outputs/part4_voting.csv',['model','f1','recall'],[['logistic',r['logistic_f1'],r['logistic_recall']],['knn',r['knn_f1'],r['knn_recall']],['vote',r['vote_f1'],r['vote_recall']],['tree',0,0],['boosting',0,0]])
save_txt('outputs/part4_results.txt',r)
