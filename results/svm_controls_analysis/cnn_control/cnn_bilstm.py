#!/usr/bin/env python3

import argparse, copy, json, math, platform, random, shutil, sys, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from random_forest import load_data, sha256, threshold_for_fpr, metrics, paired_interval, CATEGORICAL, ABLATE

def preprocessor(features):
    numeric=[c for c in features if c not in CATEGORICAL]
    return ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32),CATEGORICAL),('num',MinMaxScaler(clip=True),numeric)])

# Keep feature positions fixed when hiding the two TTL inputs.
def feature_grid(a,question,removed,side):
    a=a.copy()
    if question=='Q2':a[:,removed]=0
    a=np.pad(a,((0,0),(0,side*side-a.shape[1])))
    return a.reshape(-1,1,side,side)

# Build the model that learns to recognise attacks.
class CBF(nn.Module):
    def __init__(self):
        super().__init__()
        # Find patterns in the feature grid.
        self.conv=nn.Sequential(nn.Conv2d(1,64,2),nn.ReLU(),nn.Conv2d(64,128,2),nn.ReLU(),nn.Conv2d(128,256,2),nn.ReLU(),nn.MaxPool2d(2),nn.BatchNorm2d(256))
        # Read feature patterns in both directions, not over time.
        self.rnn=nn.LSTM(256,64,batch_first=True,bidirectional=True)
        # Hide some outputs during training to help prevent overfitting.
        self.dropout=nn.Dropout(.5)
        self.out=nn.Linear(128,1)
    def forward(self,x):
        z=self.conv(x).flatten(2).transpose(1,2)
        _,(h,_)=self.rnn(z)
        return self.out(self.dropout(torch.cat([h[-2],h[-1]],1))).squeeze(1)

# Give harder examples more attention when calculating training error.
def focal(logits,y):
    ce=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none')
    pt=torch.exp(-ce)
    alpha=torch.where(y==1,.25,.75)
    return (alpha*(1-pt).pow(2)*ce).mean()

# Wait for the Mac GPU so timings include all its work.
def sync(device):
    if device=='mps':torch.mps.synchronize()

# Set random seeds so runs can be repeated more consistently.
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.backends.mps.is_available():torch.mps.manual_seed(seed)

# Get attack scores without changing the model.
@torch.no_grad()
def predict(model,x,batch):
    model.eval()
    return torch.cat([model(a).sigmoid() for a in x.split(batch)]).cpu().numpy()

# Train one model and keep its best version based on validation results.
def fit(x,y,v,vy,vm,seed,args,path):
    seed_all(seed);model=CBF().to(args.device)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    hist=[];best=-1;best_loss=float('inf');best_epoch=0;state=None
    start=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train();total=0
        # Shuffle the training rows for each pass through the data.
        order=torch.randperm(len(y)).to(args.device)
        # Learn from small groups of training rows at a time.
        for ids in order.split(args.batch):
            opt.zero_grad(set_to_none=True)
            loss=focal(model(x[ids]),y[ids])
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            total+=float(loss.detach().cpu())*len(ids)
        # Check performance on validation data.
        pv=predict(model,v,args.batch)
        threshold=threshold_for_fpr(pv,vm.attack_cat.eq('Normal'),.01)
        score=float((pv[vm.attack_cat.ne('Normal')]>threshold).mean())
        vl=float(-(vy*np.log(np.clip(pv,1e-7,1-1e-7))+(1-vy)*np.log(np.clip(1-pv,1e-7,1))).mean())
        hist.append(dict(epoch=epoch,train_focal_loss=total/len(y),validation_bce=vl,validation_seen_recall=score,threshold=threshold,elapsed_seconds=time.perf_counter()-start))
        # Keep the best model so far; use lower error to break ties.
        if score>best or (score==best and vl<best_loss):
            best=score;best_loss=vl;best_epoch=epoch
            state={k:w.detach().cpu().clone() for k,w in model.state_dict().items()}
        pd.DataFrame(hist).to_csv(path/'learning_curve.csv',index=False)
        print(f'{path.name} epoch {epoch}: validation recall={score:.4f}, loss={total/len(y):.4f}, {time.perf_counter()-start:.1f}s',flush=True)
        # Stop early if validation performance stops improving.
        if epoch-best_epoch>=args.patience:break
    # Restore and save the best model, rather than the last one.
    model.load_state_dict(state);sync(args.device)
    seconds=time.perf_counter()-start
    torch.save(state,path/'model.pt')
    return model,dict(best_epoch=best_epoch,epochs_run=epoch,fit_seconds=seconds,parameters=sum(p.numel() for p in model.parameters()))

def main():
    # Read the settings supplied when running this file.
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path(__file__).parent/'data')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--families',default='all');p.add_argument('--seeds',default='42,43,44')
    p.add_argument('--epochs',type=int,default=50);p.add_argument('--patience',type=int,default=5)
    p.add_argument('--batch',type=int,default=512);p.add_argument('--device',default='mps')
    p.add_argument('--evaluate',action='store_true');p.add_argument('--resume',action='store_true')
    args=p.parse_args();torch.set_num_threads(4)
    assert args.epochs>0 and args.patience>0 and args.batch>0
    args.output.mkdir(parents=True,exist_ok=args.resume)
    # Load the data and check it matches the saved dataset details.
    manifest,data,meta=load_data(args.data)
    families=manifest['families'] if args.families=='all' else args.families.split(',')
    assert set(families)<=set(manifest['families'])
    seeds=[int(x) for x in args.seeds.split(',')];assert len(set(seeds))==len(seeds)
    run=dict(script_sha256=sha256(Path(__file__)),helper_sha256=sha256(Path(__file__).with_name('random_forest.py')),manifest_sha256=sha256(args.data/'manifest.json'),python=sys.version,torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,platform=platform.platform(),args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},started_utc=pd.Timestamp.now(tz='UTC').isoformat())
    # Only resume when the code, data and settings match the earlier run.
    if args.resume:
        old=json.loads((args.output/'run.json').read_text())
        for k in ['script_sha256','helper_sha256','manifest_sha256']:assert old[k]==run[k],k
        for k in ['families','seeds','epochs','patience','batch','device','evaluate']:assert old['args'][k]==run['args'][k],k
    else:
        (args.output/'run.json').write_text(json.dumps(run,indent=2))
        for name in ['cnn_bilstm.py','random_forest.py','CNN_PROTOCOL.md','requirements-cnn.txt']:
            shutil.copy2(Path(__file__).with_name(name),args.output/name)
    rows=[];intervals=[];all_meta=[]
    # Test each attack family as an unseen type of attack.
    for family in families:
        # Leave this family out of training and validation.
        tm=meta['train'].attack_cat.ne(family);vmask=meta['validation'].attack_cat.ne(family)
        tr=data['train'].loc[tm];va=data['validation'].loc[vmask];vm=meta['validation'].loc[vmask]
        assert not (meta['train'].loc[tm].attack_cat==family).any()
        assert not (vm.attack_cat==family).any()
        numeric=[c for c in manifest['features'] if c not in CATEGORICAL]
        # Convert categories to numbers and scale numeric values using training data.
        pre=preprocessor(manifest['features'])
        t0=time.perf_counter();train=pre.fit_transform(tr[manifest['features']]).astype('float32');valid=pre.transform(va[manifest['features']]).astype('float32')
        # Keep final test data aside until training is finished.
        names=pre.get_feature_names_out().tolist();side=max(8,math.ceil(math.sqrt(len(names))))
        removed=[i for i,n in enumerate(names) if n in ['num__'+c for c in ABLATE]];assert len(removed)==2
        fdir=args.output/family;fdir.mkdir(exist_ok=True);joblib.dump(pre,fdir/'preprocessor.joblib')
        (fdir/'features.json').write_text(json.dumps(dict(encoded_names=names,side=side,zeroed_Q2_indices=removed,train_rows=len(tr),validation_rows=len(va),preprocessing_seconds=time.perf_counter()-t0),indent=2))
        # Arrange each row into a square grid for the CNN.
        def tensor(a,question):
            return torch.from_numpy(feature_grid(a,question,removed,side)).to(args.device)
        paired={'Q1':[],'Q2':[]}
        # Compare all features (Q1) with the two features hidden (Q2).
        for question in ['Q1','Q2']:
            x=tensor(train,question);v=tensor(valid,question);y=torch.tensor(tr.label.to_numpy(),dtype=torch.float32,device=args.device)
            # Repeat training with each random seed.
            for seed in seeds:
                rd=fdir/f'{question}_{seed}';rd.mkdir(exist_ok=True)
                if (rd/'complete.json').exists() and args.resume:
                    record=json.loads((rd/'complete.json').read_text());rows+=record['metrics'];all_meta.append(record['training'])
                    # Measure performance on the final test data when requested.
                    if args.evaluate:paired[question].append(np.load(rd/'predictions.npz')['prediction'])
                    continue
                model,training=fit(x,y,v,va.label.to_numpy(),vm,seed,args,rd)
                training.update(family=family,question=question,seed=seed)
                # Check performance on validation data.
                pv=predict(model,v,args.batch);threshold=threshold_for_fpr(pv,vm.attack_cat.eq('Normal'),.01)
                local=[]
                for split,frame,categories,prob in [('validation',va,vm.attack_cat,pv)]:
                    row=metrics(frame.label,prob,categories,threshold,family);local.append(dict(family=family,question=question,seed=seed,split=split,**row))
                # Measure performance on the final test data when requested.
                if args.evaluate:
                    sync(args.device);t0=time.perf_counter()
                    test=tensor(pre.transform(data['test'][manifest['features']]).astype('float32'),question)
                    pt=predict(model,test,args.batch);sync(args.device)
                    training['test_transform_predict_seconds']=time.perf_counter()-t0
                    row=metrics(data['test'].label,pt,meta['test'].attack_cat,threshold,family)
                    row.update(roc_auc=float(roc_auc_score(data['test'].label,pt)),precision=float(precision_score(data['test'].label,pt>threshold,zero_division=0)),attack_recall=float(recall_score(data['test'].label,pt>threshold)))
                    local.append(dict(family=family,question=question,seed=seed,split='test',**row))
                    pred=(pt>threshold).astype(np.uint8);paired[question].append(pred)
                    np.savez_compressed(rd/'predictions.npz',score=pt,prediction=pred,source_id=meta['test'].source_id.to_numpy())
                    del test
                # Save scores and results so they can be checked later.
                np.savez_compressed(rd/'validation.npz',score=pv,source_id=vm.source_id.to_numpy())
                rows+=local;all_meta.append(training)
                (rd/'complete.json').write_text(json.dumps(dict(metrics=local,training=training),indent=2))
                pd.DataFrame(rows).to_csv(args.output/'metrics.csv',index=False)
                pd.DataFrame(all_meta).to_csv(args.output/'timings.csv',index=False)
                print('COMPLETED',family,question,seed,flush=True)
                del model
            del x,v,y
        # Estimate uncertainty in the change from Q1 to Q2.
        if args.evaluate:intervals.append(paired_interval(meta['test'],paired['Q1'],paired['Q2'],family))
        pd.DataFrame(intervals).to_csv(args.output/'paired_intervals.csv',index=False)
    # Summarise the results across seeds and mark the run as finished.
    df=pd.DataFrame(rows);df.to_csv(args.output/'metrics.csv',index=False)
    cols=['unseen_recall','seen_recall','fpr','accuracy','binary_f1','average_precision']
    df.groupby(['family','question','split'])[cols].agg(['mean','std']).to_csv(args.output/'summary.csv')
    pd.DataFrame(all_meta).to_csv(args.output/'timings.csv',index=False)
    (args.output/'COMPLETE').write_text(pd.Timestamp.now(tz='UTC').isoformat())

if __name__=='__main__':main()
