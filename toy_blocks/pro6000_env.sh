# Host (no Docker, no sudo) simulator shell on igvi-pro6000-1. From the repository root:
#   source toy_blocks/pro6000_env.sh
# The machine has the compute-only NVIDIA driver 595.91.07, so the graphics (Vulkan/EGL) user-space
# libraries come from the matching driver .run extracted to ~/opt/nvidia-595.91.07 (by ~/tb_setup.sh),
# and libGLU/libOpenGL from Ubuntu debs unpacked to ~/opt/simdeps.
NV="$HOME/opt/nvidia-595.91.07"; DEPS="$HOME/opt/simdeps"
export LD_LIBRARY_PATH="$NV:$DEPS/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$HOME/opt/icd/nvidia_icd.json"
export __EGL_VENDOR_LIBRARY_DIRS="$HOME/opt/icd/egl:/usr/share/glvnd/egl_vendor.d"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"   # booked GPU only
export PATH="$HOME/.local/bin:$PATH"
source scripts/sim_env.sh
