"""Evaluate saved editing plans against the packaged regression fixtures."""
import argparse
import json
import os
from pathlib import Path
import sys

bundle = Path(__file__).resolve().parents[1]
upgrade = bundle
sys.path.insert(0,str(upgrade/"src"))
from evaluate_edit_decisions import evaluate
from structured_nlp import StructuredParser
from webapp import Workspace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",default="Interactive",choices=("E-final","E-final-numeric","Interactive"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--scene",type=Path,required=True)
    parser.add_argument("--weights", type=Path, default=Path(os.getenv("L2M_T0_PATH", "checkpoints/structured.pt")))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--encoder",type=Path,default=os.getenv("L2M_ENCODER_DIR"))
    args=parser.parse_args()
    if args.encoder is None:
        parser.error("Provide --encoder or L2M_ENCODER_DIR.")
    args.output.mkdir(parents=True,exist_ok=False)
    nlp=StructuredParser(args.weights,encoder_dir=args.encoder,device="cpu")
    reference=args.source
    vendor=bundle/"assets/vendor/scene_recon/web/vendor"
    for file in sorted(Path(__file__).with_name("fixtures").glob("*.json")):
        cases=json.loads(file.read_text())["rows"]
        ws=Workspace(reference,args.scene,vendor,generator=object(),neural=nlp,decision_profile=args.profile)
        result=evaluate(ws,cases)
        (args.output/file.name).write_text(json.dumps(result,indent=2,ensure_ascii=False))
        print(file.name,result["counts"]["correct"],"/",len(cases))


if __name__=="__main__":
    main()
