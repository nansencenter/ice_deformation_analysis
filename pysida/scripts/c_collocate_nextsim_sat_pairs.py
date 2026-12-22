#!/usr/bin/env python
import sys

import numpy as np

from pysida.lib import MeshFileList, collocate_pairs, BaseRunner

class Runner(BaseRunner):
    # nominal neXtSIM mesh resolution
    resolution = 10000
    # minimal angle of triangles, degrees (replaces r_min = 0.13)
    min_angle = 12
    # distance from RGPS nodes to neXtSIM nodes for initial subset
    distance_upper_bound1 = 100000
    max_pair_time_diff = 2 * 60 * 60  # 2 hours in seconds
    cores = 4

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # maximal edge length of triangles (replaces a_max = 2 * resolution**2)
        self.max_edge = 2.15 * self.resolution

    def __call__(self, src_file, src_dir, dst_file_sat, dst_file_nextsim):
        if self.skip_processing(dst_file_sat): return dst_file_sat, dst_file_nextsim
        with np.load(src_file, allow_pickle=True) as ds:
            sat_src_pairs = ds['pairs']
        mfl = MeshFileList(src_dir, lazy=True)
        pairs = collocate_pairs(
            sat_src_pairs,
            mfl,
            self.max_edge,
            self.min_angle,
            self.distance_upper_bound1,
            self.max_pair_time_diff,
            cores=self.cores
        )
        sat_pairs, nextsim_pairs = [], []
        for sat_pair_nextsim_pair in pairs:
            if sat_pair_nextsim_pair and len(sat_pair_nextsim_pair) == 2:
                sat_pairs.append(sat_pair_nextsim_pair[0])
                nextsim_pairs.append(sat_pair_nextsim_pair[1])
        print(dst_file_sat, 'N pairs:', len(sat_pairs))
        np.savez(dst_file_sat, pairs=sat_pairs)
        print(dst_file_nextsim, 'N pairs:', len(nextsim_pairs))
        np.savez(dst_file_nextsim, pairs=nextsim_pairs)
        return dst_file_sat, dst_file_nextsim

if __name__ == '__main__':
    src_file = str(sys.argv[1])
    src_dir = str(sys.argv[2])
    dst_file_sat = str(sys.argv[3])
    dst_file_nextsim = str(sys.argv[4])
    Runner()(src_file, src_dir, dst_file_sat, dst_file_nextsim)