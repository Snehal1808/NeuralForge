
import argparse, yaml, os, pandas as pd
from neuralforge.data.datasets import make_eval_dataset, make_loader
from neuralforge.training.build import build_method
from neuralforge.evaluation.probes import extract_features, train_linear_probe, knn_evaluate
from neuralforge.utils import get_device

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--output",default="outputs/results/probe_results.csv")
    args=p.parse_args()
    cfg=yaml.safe_load(open(args.config)); base=yaml.safe_load(open("configs/experiment.yaml")); base.update(cfg); cfg=base
    device=get_device(cfg["device"])
    model=build_method(cfg).to(device)
    ckpt=__import__("torch").load(args.checkpoint,map_location=device,weights_only=False)
    model.load_state_dict(ckpt["model"])
    encoder = model.encoder if cfg["method"]=="simclr" else (model.online_encoder if cfg["method"]=="byol" else model.query_encoder)
    tr=make_loader(make_eval_dataset(cfg["dataset"],cfg["data_root"],True,cfg["image_size"]),cfg["eval_batch_size"],False,cfg["num_workers"])
    te=make_loader(make_eval_dataset(cfg["dataset"],cfg["data_root"],False,cfg["image_size"]),cfg["eval_batch_size"],False,cfg["num_workers"])
    xtr,ytr=extract_features(encoder,tr,device); xte,yte=extract_features(encoder,te,device)
    linear,_=train_linear_probe(xtr,ytr,xte,yte,device=device)
    knn=knn_evaluate(xtr,ytr,xte,yte)
    os.makedirs(os.path.dirname(args.output),exist_ok=True)
    pd.DataFrame([{"method":cfg["method"],"evaluation":"linear_probe",**linear},
                  {"method":cfg["method"],"evaluation":"knn",**knn}]).to_csv(args.output,index=False)
    print(pd.read_csv(args.output))
if __name__=="__main__": main()
