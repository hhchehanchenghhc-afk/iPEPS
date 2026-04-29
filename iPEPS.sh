#!/bin/bash
#SBATCH --job-name=SU
#SBATCH --output=slurm-%j-%x.log
#SBATCH --mail-type=END,FAIL
#SBATCH --partition=4T64c
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks 64  #number of cores
# =================================================================
# 定义工作路径和参数 (Define Paths and Parameters)
# =================================================================
set -e

cd
source /share/home/weiyj/iPEPS/env_make.sh

cd /share/home/weiyj/iPEPS/build
cmake .. \
    -DCMAKE_CXX_COMPILER=g++ \
    -DCMAKE_BUILD_TYPE=Release \
    -DMY_LIBS_ROOT="/share/home/weiyj/local"

make 

#mpirun -np 1 ./SU
./main --output-dir ./run_energy --mu 55






