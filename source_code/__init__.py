"""TB detection source. Three packages: common (shared), yolo, torchvision.

`torchvision` is a package here, never a bare directory on sys.path — a
top-level dir with that name shadows the real PyTorch library as an empty
namespace package. Import it as `source_code.torchvision`.
"""
