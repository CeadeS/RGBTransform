try:
    import torch
    del torch
    from .rgb_transform_torch import *
    torch_present=True
except ModuleNotFoundError:
    print("Pytorch falling back to numpy. Install pytorch for increased performance.")
    torch_present=False
    
if torch_present:
    from .rgb_transform_torch import *
else:
    from .rgb_transform_numpy import *
    