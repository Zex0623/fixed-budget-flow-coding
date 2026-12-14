"""Read identical study inputs from the extracted v1.5.0 package or its v1.4.0 source."""
from pathlib import Path
import contextlib, hashlib, zipfile
INPUT_DIGEST = "fba40f38fe10bee59edacfbcf5c7e3e416112b57e47e38dd10e8e5434e2d6d39"
SOURCE_ZIP = "297633d403371c96d36e4d86f50e2a4d3b30248af26a9635dca64bf766ccc28a"

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

class Extracted:
    def __init__(self,root):
        self.root=root.resolve()
        inventory=Path(__file__).with_name("study_inputs.sha256")
        if digest(inventory)!=INPUT_DIGEST:
            raise ValueError("Unexpected study input manifest")
        self.files={}
        for line in inventory.read_text("utf8").splitlines():
            expected,name=line.split("  ",1)
            path=(self.root/name).resolve()
            if not path.is_relative_to(self.root) or not path.is_file() or digest(path)!=expected:
                raise ValueError("Missing or changed input: "+name)
            self.files[name]=path

    def read(self,name):
        return self.files[name].read_bytes()

@contextlib.contextmanager
def inputs(path):
    if path.is_dir():
        yield Extracted(path)
    else:
        if digest(path)!=SOURCE_ZIP:
            raise ValueError("Use the extracted v1.5.0 root or the original v1.4.0 attachment")
        with zipfile.ZipFile(path) as source:
            yield source
