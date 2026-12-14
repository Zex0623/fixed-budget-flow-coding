"""Check integrity and optionally compare a replay, allowing floating-point roundoff."""
from pathlib import Path
import argparse,hashlib,csv,gzip,math
ap=argparse.ArgumentParser()
ap.add_argument('--compare',type=Path)
opt=ap.parse_args()
base=Path(__file__).resolve().parent
for line in (base/'SHA256SUMS').read_text('utf8').splitlines():
    digest,name=line.split('  ',1)
    assert hashlib.sha256((base/name).read_bytes()).hexdigest()==digest,name
print('File hashes verified.')
def rows(file):
    with (gzip.open if file.suffix=='.gz' else open)(file,'rt',encoding='utf-8-sig',newline='') as fh:
        return list(csv.DictReader(fh))
def equal(a,b):
    if a==b: return True
    try: return math.isclose(float(a),float(b),rel_tol=2e-5,abs_tol=1.e-9)
    except ValueError: return False
for name,n in [('source.csv.gz',4212),('external.csv.gz',11718),('poseidon.csv.gz',3456),('additional.csv.gz',3456),('summary.csv',108),('paired.csv',936),('contributions.csv',2)]:
    data=rows(base/'results'/name)
    assert len(data)==n
    if name.endswith('.gz'):
        keys={(r['flow'],r['window'],r['method'],r['B']) for r in data}
        assert len(keys)==n and all(len(x['sha256'])==64 for x in data)
    if opt.compare:
        replay=rows(opt.compare/name)
        assert len(replay)==n
        for i,(a,b) in enumerate(zip(data,replay)):
            assert a.keys()==b.keys()
            for key in a:
                assert (a[key]==b[key] if key=='sha256' else equal(a[key],b[key])),(name,i,key,a[key],b[key])
    print(name,n,'matched' if opt.compare else 'checked')
assert len(rows(base/'calibration/validation_packets.csv'))==10380
print('Validation and test counts verified.')
if opt.compare:
    for name in ("calibrated_pairs.csv","validation_summary.csv","validation_packets.csv"):
        original=rows(base/"calibration"/name)
        replay=rows(opt.compare.parent/"calibration"/name)
        assert len(original)==len(replay)
        for i,(a,b) in enumerate(zip(original,replay)):
            assert a.keys()==b.keys()
            for key in a:
                assert equal(a[key],b[key]),(name,i,key,a[key],b[key])
        print(name,len(original),"matched")
