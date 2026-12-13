"""Timing sensitivity: score-based selection versus fixed, adaptive and dual encodes."""
from check_codec import *


class ScoredCodec(AdaptiveCodec):
    def __init__(self,shape,root_weight):
        super().__init__(shape,root_weight)
        self.weight64=self.w.astype('f8')**2

    def encode(self,field,budget,mode='adaptive'):
        if mode not in ('cutoff16','cutoff_compact','dual16'):
            return super().encode(field,budget,mode)
        mean_mode,joint_mode=('m1','m4') if mode=='cutoff_compact' else ('mean16','joint16')
        a=super().encode(field,budget,mean_mode)
        u=self.decode(a).astype('f8')
        x=field.astype('f8')
        if mode=='dual16':
            b=super().encode(field,budget,joint_mode)
            v=self.decode(b).astype('f8')
            return b if np.mean((u-x)**2)>=1.05**2*np.mean((v-x)**2) else a
        v=np.mean(self.weight64*(x-x.mean(axis=0))**2)
        d=np.mean(self.weight64*(x-u)**2)
        return super().encode(field,budget,joint_mode) if d>0 and v/d>=.515 else a


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('archive',type=Path,help='v1.0.2 WindField_Code_Data_Results.zip')
    ap.add_argument('--dest',type=Path,default=HERE/'cutoff_timing')
    args=ap.parse_args()
    with ZipFile(args.archive) as z:
        timing(z,args.dest,ScoredCodec,('mean16','joint16','cutoff16','dual16','m1','m4','cutoff_compact','adaptive'))
