"""Fetch only pinned small publisher files by default, or fetch the BF16 checkpoint on a suitable machine."""
import argparse,hashlib,json,shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('destination',type=Path);p.add_argument('--weights',action='store_true');a=p.parse_args()
    m=json.loads((HERE/'manifest.json').read_text());a.destination.mkdir(parents=True,exist_ok=True)
    files=[k for k in m if isinstance(m[k],list)]
    if a.weights:
        missing=sum(v['size'] for k,v in m['shards'].items() if not (a.destination/k).exists())
        if shutil.disk_usage(a.destination).free<missing:raise ValueError('Insufficient storage for complete BF16 files')
        files+=list(m['shards'])+list(m['tokenizer_and_generation_files'])
    for n in files:
        f=Path(hf_hub_download(m['repo'],filename=n,revision=m['revision'],local_dir=a.destination))
        with f.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if n in m['shards']:assert digest==m['shards'][n]['oid']
        elif n in m['tokenizer_and_generation_files']:assert digest==m['tokenizer_and_generation_files'][n][1]
        elif n in m:assert digest==m[n][1]
        print(n,digest)
if __name__=='__main__':main()
