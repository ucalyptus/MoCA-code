from typing import Optional
import torch
import torch.nn.functional as F

class RectifiedFlow:
    """
    Rectified Flow Matching (Section 3.3.2).
    L = E [ || (epsilon - Z0) - v_theta(Zt, t, I) ||^2 ]
    Zt = (1-t)Z0 + t*epsilon
    """
    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    def forward_loss(
        self,
        z0: torch.Tensor,
        t: torch.Tensor,
        image_tokens: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        z0: (B, N, L, D) - Clean latents
        t: (B,) - Times sampled from U(0,1)
        image_tokens: (B, L_img, D)
        """
        # Sample noise
        epsilon = torch.randn_like(z0)

        # Interpolate
        # Zt = (1-t)Z0 + t*epsilon
        # Broadcast t: (B, 1, 1, 1)
        t_b = t.view(-1, 1, 1, 1)
        zt = (1 - t_b) * z0 + t_b * epsilon

        # Target velocity
        # v = epsilon - Z0 (Standard Rectified Flow usually targets Z1 - Z0 = epsilon - Z0)
        target = epsilon - z0

        # Classifier-Free Guidance: Randomly drop condition with 10% probability (Section 3.3.2)
        if self.model.training and torch.rand(1).item() < 0.1:
            image_tokens = None

        v_pred = self.model(zt, t, image_tokens, training=True)
        
        # MSE Loss
        loss = F.mse_loss(v_pred, target)
        return loss

    @torch.no_grad()
    def sample(
        self,
        z_init: torch.Tensor,
        steps: int = 50,
        image_tokens: Optional[torch.Tensor] = None,
        cfg_scale: float = 1.0
    ) -> torch.Tensor:
        """
        Euler ODE solver for sampling with classifier-free guidance.

        Args:
            z_init: Initial noise (B, N, L, D)
            steps: Number of ODE solver steps
            image_tokens: Optional image conditioning (B, L_img, D)
            cfg_scale: Classifier-free guidance scale (1.0 = no guidance)

        Returns:
            Generated clean latents (B, N, L, D)
        """
        B, N, L, D = z_init.shape
        dt = 1.0 / steps
        z = z_init
        
        for i in range(steps):
            t_val = i / steps
            t = torch.full((B,), t_val, device=z.device, dtype=z.dtype)

            # CFG
            if cfg_scale != 1.0:
                # Unconditional
                v_uncond = self.model(z, t, None, training=False)
                # Conditional
                v_cond = self.model(z, t, image_tokens, training=False)
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                v = self.model(z, t, image_tokens, training=False)

            # Safety check for numerical issues in velocity
            if not torch.isfinite(v).all():
                print(f"Warning: Non-finite velocity at step {i}/{steps}, replacing with safe values")
                v = torch.nan_to_num(v, nan=0.0, posinf=1e6, neginf=-1e6)

            # Clip velocity for stability (prevents exploding gradients in ODE integration)
            v = torch.clamp(v, -10.0, 10.0)

            # Euler step
            z = z + v * dt

            # Check for divergence in latent values
            if z.abs().max() > 100.0:
                print(f"Warning: Large latent values detected at step {i}/{steps}, clipping to safe range")
                z = torch.clamp(z, -100.0, 100.0)

        return z
