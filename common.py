import csv, os, math
import numpy as np
DATA='data/records.csv'
def load():
 with open(DATA,newline='') as f: rows=list(csv.DictReader(f))
 names=list(rows[0]); a=np.array([[float(r[k]) if k!='record_id' else i for k in names] for i,r in enumerate(rows)])
 return names,a
 def _unused(): pass
def save_txt(path, d):
 with open(path,'w') as f:
  for k,v in d.items(): f.write(f'{k} = {v if isinstance(v,str) else ("yes" if v is True else "no" if v is False else f"{v:.4f}" if isinstance(v,(float,np.floating)) else v)}\n')
def csvout(path,header,rows):
 with open(path,'w',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
def metrics(y,p):
 y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=int);tp=int(((y==1)&(p==1)).sum());fp=int(((y==0)&(p==1)).sum());tn=int(((y==0)&(p==0)).sum());fn=int(((y==1)&(p==0)).sum())
 div=lambda a,b:a/b if b else 0
 prec=div(tp,tp+fp);rec=div(tp,tp+fn)
 return dict(tp=tp,fp=fp,tn=tn,fn=fn,accuracy=div(tp+tn,len(y)),precision=prec,recall=rec,specificity=div(tn,tn+fp),f1=div(2*prec*rec,prec+rec))
def split(a):
 y=a[:,8].astype(int); tr=[];te=[]
 for c in (0,1):
  ix=np.where(y==c)[0]; n=len(ix)*7//10;tr.extend(ix[:n]);te.extend(ix[n:])
 return np.array(sorted(tr)),np.array(sorted(te))
def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-40,40)))
def fitlog(X,y,eta=.1,steps=1000,check=()):
 w=np.zeros(X.shape[1]);b=0.; out={}
 def loss(X,y,w,b):
  p=np.clip(sigmoid(X@w+b),1e-12,1-1e-12);return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
 out[0]=loss(X,y,w,b)
 for i in range(1,steps+1):
  p=sigmoid(X@w+b);w-=eta*(X.T@(p-y))/len(y);b-=eta*np.mean(p-y)
  if i in check:out[i]=loss(X,y,w,b)
 return w,b,out
