import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from dataset_download import run_job
from fetch_examples import DownloadCancelled


class DatasetJobTests(unittest.TestCase):
    def test_verified_completion_and_progress_are_machine_readable(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary); events=[]

            def fetch(dataset_id,cache,progress,cancel,max_bytes):
                self.assertFalse(cancel())
                progress({"phase":"downloading","bytes_done":125,"files_done":1,"files_total":2})
                root=cache/dataset_id;root.mkdir()
                (root/"SOURCE.json").write_text('{"complete":true}')
                return {"dataset":dataset_id,"path":str(root),"downloaded_bytes":125,"frames":2}

            status=run_job("test_data",cache,1000,None,events.append,fetch)
            self.assertEqual(status,0)
            self.assertEqual(events[-1]["type"],"complete")
            self.assertEqual(events[-1]["bytes_done"],125)
            self.assertEqual(Path(events[-1]["path"]),(cache/"test_data").resolve())
            self.assertEqual(events[1]["files_total"],2)
            for event in events:
                json.dumps(event,allow_nan=False)

    def test_cancel_before_start_never_enters_fetcher(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary); marker=cache/"cancel";marker.touch();events=[]

            def unexpected(**kwargs):
                self.fail("Cancelled job started network work")

            self.assertEqual(run_job("test",cache,1000,marker,events.append,unexpected),2)
            self.assertEqual(events[-1]["type"],"cancelled")

    def test_cancel_during_transfer_preserves_progress_and_partial_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary);marker=cache/"cancel";events=[]

            def fetch(dataset_id,cache,progress,cancel,max_bytes):
                (cache/"partial").write_bytes(b"downloaded frame")
                progress({"phase":"downloading","bytes_done":123})
                marker.touch()
                if cancel():raise DownloadCancelled("Cancelled by user")

            self.assertEqual(run_job("test",cache,1000,marker,events.append,fetch),2)
            self.assertEqual(events[-1]["bytes_done"],123)
            self.assertEqual(events[-1]["type"],"cancelled")
            self.assertTrue((cache/"partial").is_file())

    def test_errors_and_incomplete_or_wrong_outputs_never_report_ready(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary)

            def failed(*args,**kwargs):raise OSError("Connection closed")

            events=[]
            self.assertEqual(run_job("test",cache,1000,None,events.append,failed),1)
            self.assertIn("Connection closed",events[-1]["error"])

            def incomplete(dataset_id,cache,**kwargs):
                root=cache/dataset_id;root.mkdir()
                (root/"SOURCE.json").write_text('{"complete":false}')
                return {"path":str(root)}

            events=[]
            self.assertEqual(run_job("incomplete",cache,1000,None,events.append,incomplete),1)
            self.assertEqual(events[-1]["type"],"error")

            def wrong(dataset_id,cache,**kwargs):return {"path":str(cache.parent)}

            events=[]
            self.assertEqual(run_job("wrong",cache,1000,None,events.append,wrong),1)
            self.assertIn("unexpected",events[-1]["error"])


if __name__=="__main__":unittest.main()
