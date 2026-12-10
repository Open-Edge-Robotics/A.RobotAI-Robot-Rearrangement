# Copy to $CONDA_PREFIX/etc/conda/activate.d/ in the dov env.
export PYTHONNOUSERSITE=1
export DOVSG_MACHINE=default
export DOVSG_CHECKPOINT_DIR=${DOVSG_CHECKPOINT_DIR:-$HOME/workspace/checkpoints}
export DOVSG_RECORDER_DIR=${DOVSG_RECORDER_DIR:-/dovsg_data}
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST="11.0"
