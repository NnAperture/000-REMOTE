import numba
from numba import cuda

print("GPU:", cuda.get_current_device().name)
print("Max threads/block:", cuda.get_current_device().MAX_THREADS_PER_BLOCK)