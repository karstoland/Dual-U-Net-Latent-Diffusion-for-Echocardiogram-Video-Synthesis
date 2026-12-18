"""Unit tests: shapes and the key invariants of the design.  Run with `pytest -q`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy

import pytest
import torch

from echodiff.blocks import TemporalAttention, TemporalConv, rope
from echodiff.diffusion import GaussianDiffusion
from echodiff.losses import CompoundLoss, soft_dice_loss, ssim
from echodiff.lora import inject_lora, merge_lora
from echodiff.pipeline import sample_video_latents
from echodiff.unet import UNet, build_video_unet, load_image_weights, noisy_context, prefix_cond, set_video_trainable
from echodiff.vae import VAE

torch.manual_seed(0)
TINY = dict(in_ch=4, ch=32, ch_mult=(1, 2), num_res=1, attn_levels=(1,), heads=2, dropout=0.0)


def _randomize(model):
    """Zero-initialised layers would make equivalence tests trivially pass."""
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return model


def test_vae_shapes():
    vae = VAE(ch=16, ch_mult=(1, 2, 2), num_res=1)
    x = torch.randn(2, 1, 112, 112)
    recon, mask, mu, logvar = vae(x)
    assert recon.shape == x.shape and mask.shape == (2, 1, 112, 112)
    assert mu.shape == (2, 4, 28, 28) and vae.encode_latent(x).shape == (2, 4, 28, 28)


def test_image_unet_shapes_and_cfg():
    unet = UNet(**TINY)
    x, t = torch.randn(3, 4, 28, 28), torch.randint(0, 1000, (3,))
    ef = torch.tensor([20.0, 50.0, 70.0])
    assert unet(x, t, ef=ef).shape == x.shape
    assert unet(x, t, ef=ef, drop_ef=torch.tensor([True, False, True])).shape == x.shape
    assert unet(x, t).shape == x.shape


def test_video_unet_matches_image_unet_at_init():
    """Zero-init temporal layers + zero cond channels -> video model == image model per frame."""
    image = _randomize(UNet(**TINY)).eval()
    video = build_video_unet(image.config, temporal_attn_levels=(1,))
    load_image_weights(video, image.state_dict())
    video.eval()
    b, f = 2, 5
    x, t, ef = torch.randn(b, f, 4, 28, 28), torch.randint(0, 1000, (b,)), torch.tensor([30.0, 60.0])
    cond = prefix_cond(torch.randn(b, f, 4, 28, 28), torch.tensor([1, 3]), f)
    with torch.no_grad():
        out_v = video(x, t, ef=ef, cond=cond, cond_t=torch.tensor([0, 150]))
        out_i = torch.stack([image(x[:, i], t, ef=ef) for i in range(f)], 1)
    assert out_v.shape == x.shape
    assert torch.allclose(out_v, out_i, atol=1e-5), (out_v - out_i).abs().max()


def test_lora_injection_is_identity_and_merge_is_exact():
    image = _randomize(UNet(**TINY)).eval()
    ref = copy.deepcopy(image)
    replaced = inject_lora(image, rank=4, alpha=4)
    assert any(r.endswith(".emb_proj") for r in replaced)            # time + EF projection is adapted too
    x, t, ef = torch.randn(2, 4, 28, 28), torch.randint(0, 1000, (2,)), torch.tensor([40.0, 60.0])
    with torch.no_grad():
        assert torch.allclose(image(x, t, ef=ef), ref(x, t, ef=ef), atol=1e-6)
        for n, p in image.named_parameters():
            if "lora_up" in n:
                p.normal_(0, 0.05)
        adapted = image(x, t, ef=ef)
        merge_lora(image)
        assert torch.allclose(image(x, t, ef=ef), adapted, atol=1e-4)


def test_prefix_cond():
    z = torch.randn(3, 6, 4, 8, 8)
    c = prefix_cond(z, torch.tensor([1, 3, 6]), 6)
    assert c.shape == (3, 6, 5, 8, 8)
    assert c[:, :, 4, 0, 0].tolist() == [[1, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0], [1] * 6]
    assert torch.equal(c[1, :3, :4], z[1, :3]) and (c[1, 3:, :4] == 0).all()
    short = prefix_cond(z[:, :2], 2, 6)                        # context shorter than the clip is zero-padded
    assert short.shape == (3, 6, 5, 8, 8) and torch.equal(short[:, :2, :4], z[:, :2])


def test_temporal_layers_use_embedding():
    """Temporal layers are identity at init but, once trained, respond to time + EF."""
    b, f, c, emb_dim = 2, 6, 32, 64
    x = torch.randn(b * f, c, 7, 7)
    e1, e2 = torch.randn(b, emb_dim).repeat_interleave(f, 0), torch.randn(b, emb_dim).repeat_interleave(f, 0)
    for layer in (TemporalConv(c, emb_dim=emb_dim), TemporalAttention(c, 4, emb_dim=emb_dim)):
        assert torch.allclose(layer(x, e1, f), x)
        _randomize(layer)
        assert not torch.allclose(layer(x, e1, f), layer(x, e2, f), atol=1e-4)


def test_sample_video_latents_extends_to_length():
    image = UNet(**TINY)
    video = _randomize(build_video_unet(image.config, temporal_attn_levels=(1,))).eval()
    diff = GaussianDiffusion(T=1000)
    first, ef = torch.randn(2, 4, 28, 28), torch.tensor([30.0, 60.0])
    z = sample_video_latents(video, diff, first, ef, num_frames=6, context_frames=2, total_frames=13,
                             cond_noise_t=100, steps=2, guidance_scale=2.0)
    assert z.shape == (2, 13, 4, 28, 28) and torch.isfinite(z).all()


def test_video_trainable_params():
    image = UNet(**TINY)
    video = build_video_unet(image.config, temporal_attn_levels=(1,))
    load_image_weights(video, image.state_dict())
    inject_lora(video, rank=4, alpha=4)
    n_train, n_total = set_video_trainable(video)
    names = [n for n, p in video.named_parameters() if p.requires_grad]
    assert 0 < n_train < n_total
    assert all((".temporal." in n) or ("lora_" in n) or n.startswith(("conv_in.", "cond_noise_mlp.")) for n in names)
    assert any(n.startswith("cond_noise_mlp.") for n in names)


def test_noisy_context():
    diff = GaussianDiffusion(T=1000)
    z = torch.randn(3, 4, 4, 8, 8)
    noised, t = noisy_context(diff, z, torch.tensor([0, 50, 250]))
    assert t.tolist() == [0, 50, 250] and torch.equal(noised[0], z[0])     # t = 0 leaves the context clean
    err = [(noised[i] - z[i]).std().item() for i in (1, 2)]
    assert 0 < err[0] < err[1]
    assert noisy_context(diff, z, 0)[1].tolist() == [0, 0, 0]


def test_cond_noise_level_is_used():
    """No effect at init (zero-initialised), but a trained model can tell clean from noisy context."""
    image = UNet(**TINY)
    video = build_video_unet(image.config, temporal_attn_levels=(1,))
    load_image_weights(video, image.state_dict())
    video.eval()
    x, t, ef = torch.randn(1, 4, 4, 28, 28), torch.tensor([500]), torch.tensor([50.0])
    cond = prefix_cond(torch.randn(1, 4, 4, 28, 28), 2, 4)
    with torch.no_grad():
        assert torch.equal(video(x, t, ef=ef, cond=cond, cond_t=torch.tensor([0])),
                           video(x, t, ef=ef, cond=cond, cond_t=torch.tensor([200])))
        _randomize(video)
        assert not torch.allclose(video(x, t, ef=ef, cond=cond, cond_t=torch.tensor([0])),
                                  video(x, t, ef=ef, cond=cond, cond_t=torch.tensor([200])), atol=1e-5)


def test_diffusion_loss_and_ddim():
    unet = UNet(**TINY)
    diff = GaussianDiffusion(T=1000)
    z = torch.randn(2, 4, 28, 28)
    loss, info = diff.training_loss(unet, z, ef=torch.tensor([30.0, 60.0]))
    loss.backward()
    assert torch.isfinite(loss) and info["x0_pred"].shape == z.shape
    out = diff.ddim_sample(unet.eval(), (2, 4, 28, 28), steps=3, guidance_scale=2.0, ef=torch.tensor([30.0, 60.0]))
    assert out.shape == (2, 4, 28, 28) and torch.isfinite(out).all()


def test_v_prediction_roundtrip():
    diff = GaussianDiffusion(T=1000)
    x0, noise = torch.randn(4, 4, 8, 8), torch.randn(4, 4, 8, 8)
    t = torch.tensor([0, 250, 500, 999])
    xt = diff.q_sample(x0, t, noise)
    a, s = diff._coef(t, x0)
    v = a * noise - s * x0
    x0_hat, eps_hat = diff.split_prediction(xt, t, v)
    assert torch.allclose(x0_hat, x0, atol=1e-4) and torch.allclose(eps_hat, noise, atol=1e-4)


def test_losses():
    x = torch.rand(2, 1, 32, 32) * 2 - 1
    assert torch.allclose(ssim(x, x), torch.ones(2), atol=1e-5)
    mask = (torch.rand(2, 1, 32, 32) > 0.5).float()
    assert soft_dice_loss(mask * 40 - 20, mask).max() < 1e-3
    loss, logs = CompoundLoss(l1=1, ssim=0.5, gdl=0.5, dice=0.2, kl=1e-4)(
        x + 0.1, x, mask * 2 - 1, mask, torch.tensor([1.0, 0.0]), torch.zeros(2, 4, 8, 8), torch.zeros(2, 4, 8, 8))
    assert torch.isfinite(loss) and {"l1", "ssim_loss", "gdl", "dice_loss", "kl"} <= logs.keys()


@pytest.mark.parametrize("opts", [dict(temporal_pos="rope"), dict(temporal_pos="none"), dict(temporal_ffn=True),
                                  dict(temporal_padding="replicate"), dict(mid_temporal=True)])
def test_video_block_options_match_image_unet_at_init(opts):
    """Every block option still starts as the image model (new output layers are zero-initialised)."""
    image = _randomize(UNet(**TINY)).eval()
    video = build_video_unet(image.config, temporal_attn_levels=(1,), **opts)
    load_image_weights(video, image.state_dict())
    video.eval()
    b, f = 2, 5
    x, t, ef = torch.randn(b, f, 4, 28, 28), torch.randint(0, 1000, (b,)), torch.tensor([30.0, 60.0])
    cond = prefix_cond(torch.randn(b, f, 4, 28, 28), 1, f)
    with torch.no_grad():
        out_v = video(x, t, ef=ef, cond=cond)
        out_i = torch.stack([image(x[:, i], t, ef=ef) for i in range(f)], 1)
        assert torch.allclose(out_v, out_i, atol=1e-5)
        _randomize(video)
        assert torch.isfinite(video(x, t, ef=ef, cond=cond)).all()
    n_train, _ = set_video_trainable(video)
    assert n_train > 0
    if opts.get("mid_temporal"):
        assert len(video.mid[1].temporal) == 2


def test_rope_scores_depend_only_on_frame_distance():
    q, k = torch.randn(2, 4, 10, 16), torch.randn(2, 4, 10, 16)
    pos = torch.arange(10)
    s1 = rope(q, pos) @ rope(k, pos).transpose(-1, -2)
    s2 = rope(q, pos + 7) @ rope(k, pos + 7).transpose(-1, -2)
    assert torch.allclose(s1, s2, atol=1e-4)
    assert not torch.allclose(s1, q @ k.transpose(-1, -2), atol=1e-2)


def test_training_loss_mask_ignores_masked_frames():
    diff = GaussianDiffusion(T=1000)
    model = lambda x, t, **_: torch.zeros_like(x)  # noqa: E731
    x0, t = torch.randn(2, 5, 4, 8, 8), torch.tensor([100, 500])
    noise = torch.randn_like(x0)
    mask = torch.ones(2, 5, 1, 8, 8)
    mask[:, :2] = 0
    changed = x0.clone()
    changed[:, :2] += 5.0                                # only the masked (known) frames differ
    a, _ = diff.training_loss(model, x0, t=t, noise=noise, loss_mask=mask)
    b, _ = diff.training_loss(model, changed, t=t, noise=noise, loss_mask=mask)
    full, _ = diff.training_loss(model, x0, t=t, noise=noise)
    ones, _ = diff.training_loss(model, x0, t=t, noise=noise, loss_mask=torch.ones_like(mask))
    assert torch.allclose(a, b) and torch.allclose(full, ones)


def test_compound_loss_pixel_weight_bce_and_perceptual():
    x = torch.rand(2, 1, 32, 32) * 2 - 1
    y = x + 0.1 * torch.randn_like(x)
    plain = CompoundLoss(l1=1, ssim=0.5, gdl=0.5)(y, x)[0]
    ones = CompoundLoss(l1=1, ssim=0.5, gdl=0.5, pixel_weight=torch.ones(32, 32))(y, x)[0]
    assert torch.allclose(plain, ones, atol=1e-6)
    inner = torch.zeros(32, 32)
    inner[8:24, 8:24] = 1
    outside_error = x.clone()
    outside_error[..., :4, :] += 1.0                     # error only outside the weighted region
    assert CompoundLoss(l1=1, gdl=0.5, pixel_weight=inner)(outside_error, x)[0] < 1e-6
    mask = (torch.rand(2, 1, 32, 32) > 0.5).float()
    full = CompoundLoss(l1=1, dice=0.2, bce=0.2, perceptual=0.1, perceptual_pretrained=False)
    loss, logs = full(y, x, mask * 2 - 1, mask, torch.tensor([1.0, 0.0]))
    assert torch.isfinite(loss) and {"bce", "perceptual", "dice_loss"} <= logs.keys()
    assert full.vgg(x, x).abs().max() < 1e-5 and full.vgg(y, x).min() > 0
