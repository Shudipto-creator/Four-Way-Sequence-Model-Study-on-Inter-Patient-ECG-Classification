"""Bidirectional selective state-space encoder with a pure-PyTorch reference scan."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

class SelectiveSSM(nn.Module):
    """Mamba-style selective SSM reference. The scan is linear in sequence length.

    This implementation prioritizes transparent equations and correctness. It is
    much slower than the fused CUDA selective-scan kernel and must be labelled
    fallback in all efficiency records.
    """
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: float = 2.0):
        super().__init__()
        self.d_model = d_model
        self.d_inner = max(d_model, int(round(d_model * expand)))
        self.d_state, self.d_conv = d_state, d_conv
        self.dt_rank = max(1, math.ceil(d_model / 16))
        self.input_projection = nn.Linear(d_model, 2 * self.d_inner)
        self.conv = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=self.d_inner,
        )
        self.parameter_projection = nn.Linear(
            self.d_inner, self.dt_rank + 2 * d_state, bias=False
        )
        self.delta_projection = nn.Linear(self.dt_rank, self.d_inner)
        initial = torch.arange(1, d_state + 1, dtype=torch.float32).log()
        self.a_log = nn.Parameter(initial.repeat(self.d_inner, 1))
        self.skip = nn.Parameter(torch.ones(self.d_inner))
        self.output_projection = nn.Linear(self.d_inner, d_model)

    def forward(self, x, return_aux: bool = False):
        batch, length, _ = x.shape
        x_branch, z = self.input_projection(x).chunk(2, dim=-1)
        convolved = self.conv(x_branch.transpose(1, 2))[..., :length].transpose(1, 2)
        convolved = F.silu(convolved)
        params = self.parameter_projection(convolved)
        delta_raw, b_param, c_param = torch.split(
            params, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.delta_projection(delta_raw))
        a = -torch.exp(self.a_log).to(dtype=x.dtype)
        state = torch.zeros(
            batch, self.d_inner, self.d_state, device=x.device, dtype=x.dtype
        )
        outputs = []
        for step in range(length):
            dt = delta[:, step].unsqueeze(-1)
            a_bar = torch.exp(dt * a.unsqueeze(0))
            b_step = b_param[:, step].unsqueeze(1)
            x_step = convolved[:, step].unsqueeze(-1)
            state = a_bar * state + dt * b_step * x_step
            c_step = c_param[:, step].unsqueeze(1)
            y_step = (state * c_step).sum(dim=-1) + self.skip * convolved[:, step]
            outputs.append(y_step)
        y = torch.stack(outputs, dim=1)
        y = y * F.silu(z)
        output = self.output_projection(y)
        if return_aux:
            return output, {"delta": delta.detach()}
        return output

class OfficialMambaMixer(nn.Module):
    """Thin adapter for the optional official mamba-ssm CUDA implementation."""
    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: float):
        super().__init__()
        from mamba_ssm import Mamba
        self.layer = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    def estimate_delta(self, x):
        """Reconstruct the input dependent delta used by the classic Mamba block."""
        layer = self.layer
        required = ("in_proj", "conv1d", "x_proj", "dt_proj", "dt_rank", "d_state", "d_inner")
        if not all(hasattr(layer, name) for name in required):
            return None
        batch, length, _ = x.shape
        xz = layer.in_proj(x)
        x_branch, _z = xz.chunk(2, dim=-1)
        x_branch = layer.conv1d(x_branch.transpose(1, 2))[..., :length]
        x_branch = F.silu(x_branch).transpose(1, 2)
        projected = layer.x_proj(x_branch.reshape(batch * length, -1))
        dt_raw, _b, _c = torch.split(
            projected, [layer.dt_rank, layer.d_state, layer.d_state], dim=-1
        )
        delta = F.linear(dt_raw, layer.dt_proj.weight)
        if layer.dt_proj.bias is not None:
            delta = delta + layer.dt_proj.bias
        return F.softplus(delta.reshape(batch, length, layer.d_inner)).detach()

    def forward(self, x, return_aux: bool = False):
        output = self.layer(x)
        if return_aux:
            try:
                delta = self.estimate_delta(x)
            except (AttributeError, RuntimeError, ValueError):
                delta = None
            return output, {"delta": delta}
        return output

def make_mamba_mixer(
    d_model: int, d_state: int, d_conv: int, expand: float, implementation: str = "auto"
):
    if implementation not in {"auto", "kernel", "fallback"}:
        raise ValueError("implementation must be auto, kernel, or fallback")
    if implementation != "fallback" and torch.cuda.is_available():
        try:
            return OfficialMambaMixer(d_model, d_state, d_conv, expand), "kernel"
        except (ImportError, OSError, RuntimeError):
            if implementation == "kernel":
                raise RuntimeError("Requested mamba-ssm kernel is unavailable in this environment")
    elif implementation == "kernel":
        raise RuntimeError("The official Mamba kernel requires a CUDA environment")
    return SelectiveSSM(d_model, d_state, d_conv, expand), "fallback"

class BidirectionalMambaMixer(nn.Module):
    def __init__(
        self, d_model: int, d_state: int = 16, d_conv: int = 4,
        expand: float = 2.0, implementation: str = "auto", bidirectional: bool = True,
    ):
        super().__init__()
        self.forward_mixer, self.implementation = make_mamba_mixer(
            d_model, d_state, d_conv, expand, implementation
        )
        self.bidirectional = bidirectional
        self.backward_mixer = None
        if bidirectional:
            self.backward_mixer, backward_impl = make_mamba_mixer(
                d_model, d_state, d_conv, expand, implementation
            )
            if backward_impl != self.implementation:
                raise RuntimeError("Forward and backward Mamba implementations differ")

    def forward(self, x, return_aux: bool = False):
        if return_aux:
            forward, forward_aux = self.forward_mixer(x, return_aux=True)
        else:
            forward = self.forward_mixer(x)
            forward_aux = {}
        if not self.bidirectional:
            return (forward, {"delta_forward": forward_aux.get("delta")}) if return_aux else forward
        reversed_x = torch.flip(x, dims=[1])
        if return_aux:
            backward, backward_aux = self.backward_mixer(reversed_x, return_aux=True)
        else:
            backward = self.backward_mixer(reversed_x)
            backward_aux = {}
        backward = torch.flip(backward, dims=[1])
        output = 0.5 * (forward + backward)
        if return_aux:
            backward_delta = backward_aux.get("delta")
            if backward_delta is not None:
                backward_delta = torch.flip(backward_delta, dims=[1])
            return output, {
                "delta_forward": forward_aux.get("delta"),
                "delta_backward": backward_delta,
            }
        return output

class MambaResidualBlock(nn.Module):
    def __init__(
        self, d_model: int, d_state: int = 16, d_conv: int = 4,
        expand: float = 2.0, dropout: float = 0.1,
        implementation: str = "auto", bidirectional: bool = True,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mixer = BidirectionalMambaMixer(
            d_model, d_state, d_conv, expand, implementation, bidirectional
        )
        self.dropout = nn.Dropout(dropout)
        self.mamba_impl = self.mixer.implementation

    def forward(self, x, return_aux: bool = False):
        normalized = self.norm(x)
        if return_aux:
            mixed, aux = self.mixer(normalized, return_aux=True)
            return x + self.dropout(mixed), aux
        return x + self.dropout(self.mixer(normalized))

class MambaEncoder(nn.Module):
    def __init__(
        self, d_model: int = 128, layers: int = 5, d_state: int = 16,
        d_conv: int = 4, expand: float = 2.0, dropout: float = 0.1,
        implementation: str = "auto", bidirectional: bool = True,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            MambaResidualBlock(
                d_model, d_state, d_conv, expand, dropout, implementation, bidirectional
            ) for _ in range(layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.mamba_impl = self.blocks[0].mamba_impl if self.blocks else "fallback"

    def forward(self, x, return_aux: bool = False):
        delta_values = []
        for block in self.blocks:
            if return_aux:
                x, aux = block(x, return_aux=True)
                delta_values.append(aux)
            else:
                x = block(x)
        x = self.final_norm(x)
        if return_aux:
            return x, {"mamba_impl": self.mamba_impl, "delta_values": delta_values}
        return x
