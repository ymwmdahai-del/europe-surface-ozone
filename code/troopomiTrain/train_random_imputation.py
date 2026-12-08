#!/usr/bin/env python3
"""Train/evaluate ordinary random-record O3 imputation and refit on all labels."""
from __future__ import annotations
import argparse, importlib.metadata, json
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from xgboost import XGBRegressor
from config import *
from common import StreamingMetrics, feature_hash, write_json
from build_random_samples import build_samples
from train_model import cuda_available

def plot(y,p,metrics,path):
    fig,ax=plt.subplots(figsize=(7,6.5));h=ax.hexbin(y,p,gridsize=130,bins="log",mincnt=1,cmap="viridis");lo,hi=min(y.min(),p.min()),max(y.max(),p.max());ax.plot((lo,hi),(lo,hi),"k--");ax.set(xlabel="Observed 13 UTC O₃ (µg m⁻³)",ylabel="Predicted 13 UTC O₃ (µg m⁻³)",title="Random station-day imputation test");ax.text(.03,.97,"\n".join(f"{k} = {v:.3f}" for k,v in metrics.items() if k!="N")+f"\nN = {metrics['N']:,}",transform=ax.transAxes,va="top",bbox={"facecolor":"white","alpha":.9});fig.colorbar(h,ax=ax,label="log₁₀(count)");fig.tight_layout();fig.savefig(path,dpi=300);plt.close(fig)
def fit(X,y,Xv,yv,params,device,early=100):return XGBRegressor(**params,device=device,early_stopping_rounds=early).fit(X,y,eval_set=[(Xv,yv)],verbose=False)
def train(mode="pilot",force=False,days=None,workers=4,device="auto"):
    root=IMPUTATION_SAMPLE_DIR/mode;meta_path=MODEL_DIR/f"random_imputation_{mode}.json";model_path=MODEL_DIR/f"tropomi_random_imputation_{mode}.json"
    if meta_path.exists() and model_path.exists() and not force:return json.loads(meta_path.read_text())
    manifest=build_samples(mode,False,days,workers);X=np.load(root/"train/X.npy",mmap_mode="r");y=np.load(root/"train/y.npy",mmap_mode="r");Xv=np.load(root/"valid/X.npy",mmap_mode="r");yv=np.load(root/"valid/y.npy",mmap_mode="r");Xt=np.load(root/"test/X.npy",mmap_mode="r");yt=np.load(root/"test/y.npy",mmap_mode="r")
    params=dict(XGBOOST_PARAMS);params["n_estimators"]=PILOT_ESTIMATORS if mode=="pilot" else FULL_ESTIMATORS;dev="cuda" if device=="auto" and cuda_available() else ("cpu" if device=="auto" else device);model=fit(X,y,Xv,yv,params,dev);pred=model.predict(Xt);m=StreamingMetrics();m.update(yt,pred);metrics=m.result();model.save_model(model_path);plot(yt,pred,metrics,FIGURE_DIR/f"random_imputation_scatter_{mode}.png")
    best=int(model.best_iteration)+1;Xa=np.concatenate((X,Xv,Xt));ya=np.concatenate((y,yv,yt));final_params=dict(params,n_estimators=best);final=XGBRegressor(**final_params,device=dev).fit(Xa,ya,verbose=False);final_path=MODEL_DIR/f"tropomi_random_imputation_final_{mode}.json";final.save_model(final_path)
    meta={"mode":mode,"evaluation":"random independent station-date record split; not a spatial extrapolation test","metrics":metrics,"best_iteration":best-1,"params":params,"final_refit_params":final_params,"device":dev,"feature_order":FEATURES,"feature_order_sha256":feature_hash(FEATURES),"sample_manifest":manifest,"train_shape":list(X.shape),"valid_shape":list(Xv.shape),"test_shape":list(Xt.shape),"final_training_samples":int(len(ya)),"model":str(model_path),"final_model":str(final_path),"versions":{x:importlib.metadata.version(x) for x in ("xgboost","numpy","scikit-learn")}};write_json(meta_path,meta);return meta
def main():
 p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--days",type=int);p.add_argument("--workers",type=int,default=4);p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto");p.add_argument("--force",action="store_true");a=p.parse_args();print(train(a.mode,a.force,a.days,a.workers,a.device))
if __name__=="__main__":main()
