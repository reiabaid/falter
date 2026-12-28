"""Grad-CAM (Selvaraju et al., 2017): which parts of an image led to the model's answer."""
import torch
import torch.nn.functional as F


def find_layer(model):
    """The last convolution, or None for models where that says little, such as transformers."""
    if any("attention" in type(m).__name__.lower() for m in model.modules()):
        return None
    return next((m for m in reversed(list(model.modules())) if isinstance(m, torch.nn.Conv2d)), None)


def grad_cam(logits, layer, x):
    """Heat in [0, 1] shaped [N, H, W] for the class the model picks, or None if it cannot be made."""
    kept = []
    hook = layer.register_forward_hook(lambda module, args, out: kept.append(out))
    try:
        with torch.enable_grad():
            scores = logits(x.detach().clone().requires_grad_())
            act = kept[-1] if kept else None
            if not torch.is_tensor(act) or act.ndim != 4 or act.shape[-1] * act.shape[-2] < 4:
                return None
            grad, = torch.autograd.grad(scores.max(1).values.sum(), act, allow_unused=True)
    except RuntimeError:  # some layers block gradients
        return None
    finally:
        hook.remove()
    if grad is None:
        return None
    heat = (grad.mean((2, 3), keepdim=True) * act).sum(1, keepdim=True).clamp(min=0).detach()
    heat = F.interpolate(heat, x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return heat / heat.amax((1, 2), keepdim=True).clamp(min=1e-9)
