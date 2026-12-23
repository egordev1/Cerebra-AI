"""Fixed full evaluation from previously uploaded best V24 checkpoint. No optimizer."""
import argparse,json,time,resource
from pathlib import Path
import torch
from native128_v20 import load_v8
from dual_v24 import read_candidate,preview24
from conditional_v2 import sha_file
from train import tensor_hash
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--v8",required=True);p.add_argument("--threads",type=int,default=4);a=p.parse_args();torch.set_num_threads(a.threads)
 out=Path(a.out);r=json.loads((out/"training-complete.json").read_text());best=out/"uria-21m-v24-best-dev-fp16.pt";final=out/"uria-21m-v24-final-fp16.pt"
 assert sha_file(best)==r["saved_checkpoint_sha256"] and sha_file(final)==r["final_checkpoint_sha256"]
 chosen=read_candidate(best);anchor=load_v8(a.v8);begin=time.monotonic();rows,shape,obj=preview24(chosen,anchor,out)
 r.update(total_seconds=r["train_and_dev_wall_seconds"]+time.monotonic()-begin,evaluation_seconds=time.monotonic()-begin,reloaded_fp16_as_fp32_weights_sha=tensor_hash(chosen),shape_diagnostics=shape,object_template_diagnostics=obj,generation_samples=rows,peak_rss_kib=max(r["peak_rss_kib"],resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),limitations="Best updated checkpoint chosen only on DEV, exported before fixed test. Native128 outputs, heuristic geometry and RGB proxy only. Two exact own-model teachers train-only, no deployment.")
 (out/"report.json").write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n");print("URIA_V24_FINAL",json.dumps({k:v for k,v in r.items() if k not in ("generation_samples","development")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
