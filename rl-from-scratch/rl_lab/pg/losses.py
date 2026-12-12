"""Small, separately testable policy objectives."""
import torch


def clipped_policy_loss(new_logp, old_logp, advantages, clip=0.2):
    log_ratio = new_logp - old_logp.detach()
    ratio = log_ratio.exp()
    advantage = advantages.detach()
    loss = -torch.minimum(ratio*advantage, ratio.clamp(1-clip, 1+clip)*advantage).mean()
    with torch.no_grad():
        # Nonnegative sample approximation, not an exact population KL.
        approx_kl = ((ratio-1)-log_ratio).mean()
        clip_fraction = ((ratio-1).abs() > clip).float().mean()
    return loss, approx_kl, clip_fraction


def clipped_value_loss(values, old_values, targets, clip=0.2):
    clipped = old_values.detach() + (values-old_values.detach()).clamp(-clip, clip)
    return 0.5 * torch.maximum((values-targets.detach())**2, (clipped-targets.detach())**2).mean()
