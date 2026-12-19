
import argparse, yaml
from neuralforge.data.datasets import make_ssl_dataset, make_loader
from neuralforge.training.build import build_method, build_optimizer
from neuralforge.training.engine import train_ssl
from neuralforge.utils import set_seed, get_device

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--data-root",default=None)
    p.add_argument("--epochs",type=int,default=None)
    args=p.parse_args()
    with open(args.config) as f: cfg=yaml.safe_load(f)
    with open("configs/experiment.yaml") as f: base=yaml.safe_load(f)
    base.update(cfg)
    cfg=base
    if args.data_root: cfg["data_root"]=args.data_root
    if args.epochs: cfg["epochs"]=args.epochs
    set_seed(cfg["seed"]); device=get_device(cfg["device"])
    print("Device:",device)
    ds=make_ssl_dataset(cfg["dataset"],cfg["data_root"],cfg["image_size"])
    loader=make_loader(ds,cfg["batch_size"],True,cfg["num_workers"],drop_last=True)
    model=build_method(cfg).to(device)
    optimizer=build_optimizer(model,cfg)
    train_ssl(model,loader,cfg["method"],cfg["epochs"],optimizer,device,
              temperature=cfg.get("temperature",0.5),amp=cfg["amp"],
              checkpoint_dir=cfg["checkpoint_dir"])
if __name__=="__main__": main()
