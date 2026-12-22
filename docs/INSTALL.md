# Installing R²

The [installation commands](../README.md#installation) target Linux x86-64, Python 3.10 and a CUDA 12.4 build of PyTorch 2.5.0.

## Before installing

Use a GPU supported by [FlashAttention 2](https://pypi.org/project/flash-attn/2.7.3/) and a C++ compiler compatible with the CUDA toolkit.
The local CUDA compiler (`nvcc`) builds the [pointops extension](../third_party/pointops).
Check the driver, compiler and active toolkit in the same shell you will use for installation.

```bash
nvidia-smi
nvcc --version
c++ --version
```

| Component | Reference version | Notes |
| :--- | :--- | :--- |
| [PyTorch](https://pytorch.org/get-started/previous-versions/) | 2.5.0 + cu124 | Install before building CUDA extensions. |
| [torch-cluster and torch-scatter](https://data.pyg.org/whl/torch-2.5.0+cu124.html) | 1.6.3 and 2.1.2 | Use wheels matching Python, PyTorch and CUDA. |
| [spconv-cu120](https://pypi.org/project/spconv-cu120/2.3.6/) and [cumm-cu120](https://pypi.org/project/cumm-cu120/0.4.11/) | 2.3.6 and 0.4.11 | Use NumPy 1.26.4 with these versions. |
| [flash-attn](https://pypi.org/project/flash-attn/2.7.3/) | 2.7.3 | Set `MAX_JOBS=4` before installation if compilation exhausts host memory. |
| [pointops](../third_party/pointops) | Included source | Build in the active environment after installing PyTorch. |

## Check the installation

After the [installation steps](../README.md#installation), run this on a GPU host from the repository root.

```bash
python - <<'PY'
import torch
import spconv.pytorch
import torch_cluster
import torch_scatter
from flash_attn import flash_attn_varlen_qkvpacked_func
from pointops._C import farthest_point_sampling_cuda, knn_query_cuda
from r2.models import R2

assert torch.cuda.is_available(), "PyTorch cannot access a CUDA device"
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY
```

This checks CUDA visibility and extension imports.
If an extension raises an undefined-symbol error after a PyTorch upgrade, reinstall its matching wheel or rebuild it in the active environment.

Continue with [Datasets](../README.md#datasets).
