# pointops

R² uses `farthest_point_sampling_cuda` and `knn_query_cuda` from `pointops._C` for farthest point sampling and nearest neighbor search.

Install CUDA-enabled PyTorch and a matching CUDA toolkit, then build the extension from the repository root.

```bash
python -m pip install setuptools wheel packaging ninja
python -m pip install --no-build-isolation ./third_party/pointops
```

See the [installation guide](../../docs/INSTALL.md) for the reference environment and import check.

## Source and license

Bundled from [Pointcept](https://github.com/Pointcept/Pointcept).
Retain this notice and the [MIT license](LICENSE) when redistributing the source.
