import torch
import torch.nn as nn
import torch.nn.functional as F
import time

class SiluAndMut(nn.Module):
    def __init__(self):
        super(SiluAndMut, self).__init__()
    @torch.compile
    def forward(self, x):
        x, y = x.chunk(2, dim=-1)
        return F.silu(x) * y

if __name__ == '__main__':
    layer = SiluAndMut().cuda(0)
    input_tensor = torch.randn(8, 4000, 4000).to(layer.device)

    for _ in range(10):
        _ = layer(input_tensor)

    time_history = []
    for _ in range(10):
        torch.cuda.synchronize()
        start = time.time()
        output = layer(input_tensor)
        torch.cuda.synchronize()
        end = time.time()
        time_history.append(end - start)
    avg = sum(time_history) / len(time_history)
    print('avg time:', avg * 1000, 'ms')

