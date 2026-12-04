"""Square (binary) low-/high-pass masks in the centered Fourier domain."""
import torch


def lowpass_mask(H, W, cutoff, device='cpu'):
    """Keeps frequencies with |u|, |v| < int(cutoff * size) around the center."""
    mask = torch.zeros((1, 1, H, W), device=device)
    h_cut, w_cut = int(H * cutoff), int(W * cutoff)
    mask[:, :, H // 2 - h_cut:H // 2 + h_cut, W // 2 - w_cut:W // 2 + w_cut] = 1.0
    return mask


def highpass_mask(H, W, cutoff, device='cpu'):
    return 1.0 - lowpass_mask(H, W, cutoff, device)


def make_mask(filter_type, cutoff, size=224, device='cpu'):
    if filter_type == 'low':
        return lowpass_mask(size, size, cutoff, device)
    if filter_type == 'high':
        return highpass_mask(size, size, cutoff, device)
    raise ValueError(f'Unknown filter type: {filter_type}')


def fft_filter(x, mask):
    """Apply a centered frequency mask to a batch of images [B, C, H, W] (per channel)."""
    fft = torch.fft.fftshift(torch.fft.fft2(x, norm='ortho'))
    fft = torch.fft.ifftshift(fft * mask)
    return torch.fft.ifft2(fft, norm='ortho').real
