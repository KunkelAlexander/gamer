#!/bin/bash
cd "$(dirname "$0")/../../src"; mkdir -p ../binabl
COMMON="--machine=mac_arm64_local --mpi=false --gpu=false --openmp=true --hdf5=true --fftw=FFTW3 --model=ELBDM --gravity=true --gsl=true --spectral_interpolation=true --double=true"
build () { name=$1; shift
  python3 configure.py $COMMON "$@" > ../binabl/cfg_$name.log 2>&1 && make clean >/dev/null 2>&1 && make -j10 > ../binabl/make_$name.log 2>&1 && cp ../bin/gamer ../binabl/$name && echo "$name OK" || echo "$name FAILED"; }
python3 configure.py $COMMON --elbdm_scheme=WAVE --wave_scheme=GRAMFE --gramfe_scheme=MATMUL --pot_scheme=SOR > ../binabl/cfg_wave_mm_sor.log 2>&1 && make clean >/dev/null && make -j10 > ../binabl/make_wave_mm_sor.log 2>&1 && cp ../bin/gamer ../binabl/wave_mm_sor && echo wave_mm_sor OK
build wave_fft_sor  --elbdm_scheme=WAVE --wave_scheme=GRAMFE --gramfe_scheme=FFT --pot_scheme=SOR
build wave_fd2_sor  --elbdm_scheme=WAVE --wave_scheme=FD --laplacian_four=false --pot_scheme=SOR
build wave_fd4_sor  --elbdm_scheme=WAVE --wave_scheme=FD --laplacian_four=true --pot_scheme=SOR
build wave_mm_mg    --elbdm_scheme=WAVE --wave_scheme=GRAMFE --gramfe_scheme=MATMUL --pot_scheme=MG
build hyb_mm_sor    --elbdm_scheme=HYBRID --wave_scheme=GRAMFE --gramfe_scheme=MATMUL --pot_scheme=SOR
build wave_mm_sor_f4 --elbdm_scheme=WAVE --wave_scheme=GRAMFE --gramfe_scheme=MATMUL --pot_scheme=SOR --double=false
