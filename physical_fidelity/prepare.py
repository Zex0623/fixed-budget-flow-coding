"""Prepare a fresh workspace from the verified release inputs."""
import argparse,hashlib,sys,subprocess,os,zipfile,shutil
from pathlib import Path
from study_inputs import inputs, Extracted
parser=argparse.ArgumentParser()
parser.add_argument("archive",type=Path)
parser.add_argument("work",type=Path)
p=parser.parse_args()
w=p.work.resolve()
w.mkdir(exist_ok=True,parents=True)
def unpack(file,start,prefix):
 with zipfile.ZipFile(file) as z:
  for n in z.namelist():
   if n.startswith(prefix) and not n.endswith('/'):
    assert (start/n).resolve().is_relative_to(w)
    z.extract(n,start)
if any(w.iterdir()):raise ValueError("Use a new, empty workspace")
with inputs(p.archive) as source:
    if isinstance(source,Extracted):
        for name,path in source.files.items():
            if name.startswith("prior/"):continue
            target=w/name
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(path,target)
        prior=source.files["prior/v1.1.0/WindField_Code_Data_Results.zip"]
    else:
        unpack(p.archive,w,("supplement/","prior/","analysis/results/"))
        prior=w/"prior/v1.1.0/WindField_Code_Data_Results.zip"
unpack(prior,w,('base/','inputs/','adaptive/'))
shutil.copytree(w/'supplement/crops',w/'raw',dirs_exist_ok=True)
subprocess.run([sys.executable,'-B',str(w/'supplement/multi/make_multi.py'),'--release',str(prior),'--adaptive',str(w/'adaptive'),'--work',str(w/'raw')],cwd=w,check=True)
print('Fresh forecasts prepared.')
