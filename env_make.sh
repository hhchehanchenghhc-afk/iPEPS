# **核心关键**：加载我们确定好的、正确的环境模块！
# (Critical: Load the correct environment modules!)
# 手动加载GCC 12.1.0

export PATH=/share/software/gcc/12.1.0/bin:$PATH
export LD_LIBRARY_PATH=/share/software/gcc/12.1.0/lib64:$LD_LIBRARY_PATH

# 验证环境
echo "=== GCC版本 ==="
gcc --version
echo "=== GLIBCXX支持的版本 ==="
strings /share/software/gcc/12.1.0/lib64/libstdc++.so.6 | grep GLIBCXX_3.4.29

# 设置Intel编译器环境
echo "Setting up Intel compiler environment..."
source /share/intel/2022.2.0/compiler/latest/env/vars.sh
# 设置MKL环境
echo "Setting up MKL environment..."
source /share/intel/2022.2.0/mkl/latest/env/vars.sh
# 设置MPI环境
echo "Setting up MPI environment..."
source /share/intel/2022.2.0/mpi/latest/env/vars.sh

#new add
export I_MPI_HYDRA_BOOTSTRAP=fork
export I_MPI_HYDRA_BOOTSTRAP_EXEC=/bin/bash
export I_MPI_FABRICS=shm


# **核心修改**: 激活 Anaconda3 环境来使用 Python 3
# (Critical Change: Activate Anaconda3 to use Python 3)
echo "Activating Anaconda3 environment..."
source /share/software/anaconda3/bin/activate
