#!/usr/bin/env python
import sys

import numpy as np

from pysida.lib import MeshFileList, sample_nextsim_pairs, BaseRunner

class Runner(BaseRunner):
    # nominal neXtSIM mesh resolution
    resolution = 10000
    # minimal angle of triangles, degrees (replaces r_min = 0.13)
    min_angle = 12
    # distance from RGPS nodes to neXtSIM nodes for initial subset
    distance_upper_bound1 = 100000
    dub2_factor = 1.5
    cores = 4

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # maximal edge length of triangles (replaces a_max = 2 * resolution**2)
        self.max_edge = 2.15 * self.resolution
        # distance from RGPS elements to neXtSIM elements for final subset
        self.distance_upper_bound2 = self.resolution * self.dub2_factor


    def __call__(self, rfile, idir, ofile):
        if self.skip_processing(ofile): return ofile
        with np.load(rfile, allow_pickle=True) as ds:
            r_pairs = ds['pairs']
        mfl = MeshFileList(idir, lazy=True)
        n_pairs = sample_nextsim_pairs(
            r_pairs,
            mfl,
            self.max_edge,
            self.min_angle,
            self.distance_upper_bound1,
            self.distance_upper_bound2,
            cores=self.cores
        )
        n_pairs = [p for p in n_pairs if p is not None]
        print(ofile, 'N pairs:', len(n_pairs))
        np.savez(ofile, pairs=n_pairs)
        return ofile

if __name__ == '__main__':
    rfile = str(sys.argv[1])
    idir = str(sys.argv[2])
    ofile = str(sys.argv[3])
    Runner()(rfile, idir, ofile)