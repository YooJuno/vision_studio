"""Dataset download job for the native app: one JSON event per stdout line."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def run_job(dataset_id,cache,max_bytes,cancel_file,emit,fetcher=None):
    from fetch_examples import DownloadCancelled,fetch_dataset

    cache=Path(cache).expanduser().resolve()
    cancel_file=Path(cancel_file) if cancel_file is not None else None
    state={"dataset_id":dataset_id,"bytes_done":0,"max_bytes":max_bytes}

    def cancelled():
        return cancel_file is not None and cancel_file.exists()

    def progress(event):
        state.update(event)
        emit({**state,"type":"progress"})

    progress({"phase":"starting","message":"Preparing dataset download"})
    try:
        if cancelled():
            raise DownloadCancelled("Download cancelled")
        result=(fetcher or fetch_dataset)(dataset_id,cache=cache,progress=progress,
                    cancel=cancelled,max_bytes=max_bytes)
        expected=(cache/dataset_id).resolve()
        path=Path(result["path"]).resolve()
        if path!=expected or not path.is_relative_to(cache):
            raise ValueError("Downloader returned an unexpected dataset directory")
        source_path=path/"SOURCE.json"
        source=json.loads(source_path.read_bytes())
        if source.get("complete") is not True:
            raise ValueError("Dataset download has no completed source manifest")
        emit({**state,"type":"complete","phase":"complete","message":"Dataset verified and ready",
              "path":str(path),"result":result,"bytes_done":result.get("downloaded_bytes",state["bytes_done"])})
        return 0
    except DownloadCancelled as error:
        emit({**state,"type":"cancelled","phase":"cancelled","message":str(error) or "Download cancelled"})
        return 2
    except Exception as error:
        emit({**state,"type":"error","phase":"error","error":str(error),"message":str(error)})
        return 1


def main(argv=None):
    from fetch_examples import DEFAULT_CACHE,DEFAULT_LIMIT

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",required=True)
    parser.add_argument("--cache",type=Path,default=DEFAULT_CACHE)
    parser.add_argument("--max-bytes",type=int,default=DEFAULT_LIMIT)
    parser.add_argument("--cancel-file",type=Path)
    args=parser.parse_args(argv)

    def emit(event):
        print(json.dumps(event,ensure_ascii=True,allow_nan=False),flush=True)

    return run_job(args.dataset,args.cache,args.max_bytes,args.cancel_file,emit)


if __name__=="__main__":
    raise SystemExit(main())
