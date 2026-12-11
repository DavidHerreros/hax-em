#!/usr/bin/env python


from functools import partial

import jax
from jax import random as jnr, numpy as jnp
from flax import nnx
import dm_pix

from einops import rearrange

from hax.utils import *
from hax.layers import *
from hax.networks import ImageAdjustment


PRIOR_CALIBRATION_BATCHES = 16
# Stored in the model config: older checkpoints were trained on a different Zernike3D basis
ZERNIKE3DEEP_MODEL_VERSION = 2


def mse(a, b):
    return jnp.mean(jnp.square(a - b), axis=(-3, -2, -1))


def calculate_bounded_strain_loss(positions, radius_graph, consensus_distances, edge_weights, scale=0.05, eps=1e-8):
    """Saturating penalty on the relative edge strain (domains kept rigid, contacts may open): returns (loss, |strain| per edge)."""
    i, j = radius_graph
    distances = jnp.sqrt(jnp.sum((positions[i] - positions[j]) ** 2., axis=-1) + eps)
    strain = jnp.abs(distances / consensus_distances - 1.0)
    penalty = jnp.square(strain) / (jnp.square(strain) + scale ** 2)
    return jnp.sum(edge_weights * penalty) / (jnp.sum(edge_weights) + eps), strain


def patch_weights(coords, centres, width=0.4):
    """Normalized Gaussian blending weights (N, patches) and local coordinates (x - c) / rho"""
    d_centres = jnp.linalg.norm(centres[:, None] - centres[None], axis=-1) + jnp.diag(jnp.full(centres.shape[0], jnp.inf))
    rho = width * jnp.mean(jnp.min(d_centres, axis=1))
    u = (coords[:, None] - centres[None]) / rho
    return jax.nn.softmax(-0.5 * jnp.sum(u ** 2, axis=-1), axis=1), u


def patch_basis(coords, centres, width=0.4):
    """Blended local affine basis (4 * patches, N): normalized Gaussian patch weights times 1 and (x - c) / rho"""
    w, u = patch_weights(coords, centres, width)
    basis = jnp.concatenate([w[..., None], w[..., None] * u], axis=-1).reshape(coords.shape[0], -1).T
    return basis / jnp.sqrt(jnp.mean(basis ** 2, axis=1, keepdims=True))


def patch_rigidity_loss(positions, rest, weights, cxx_inv, knee=0.05):
    """Huber penalty on the Green strain of each patch's weighted affine fit (rest -> deformed positions)"""
    my = weights.T @ positions
    cyx = (weights.T @ (positions[:, :, None] * rest[:, None, :]).reshape(-1, 9)).reshape(-1, 3, 3) - my[:, :, None] * (weights.T @ rest)[:, None, :]
    F = cyx @ cxx_inv
    E = jnp.sqrt(jnp.sum(jnp.square(0.5 * (jnp.swapaxes(F, -1, -2) @ F - jnp.eye(3))), axis=(-1, -2)) + 1e-12)
    return jnp.mean(jnp.where(E < knee, 0.5 * E ** 2, knee * (E - 0.5 * knee)))


def logstd_head(in_features, out_features, *, rngs):
    # Posterior log-sigma starts small and input-independent
    return nnx.Linear(in_features, out_features, rngs=rngs, kernel_init=nnx.initializers.zeros_init(),
                      bias_init=nnx.initializers.constant(-3.0))


class Encoder(nnx.Module):
    def __init__(self, input_dim, lat_dim=10, n_layers=3, architecture="mlpnn", isVae=False, *, rngs: nnx.Rngs):
        self.input_dim = input_dim
        self.input_conv_dim = 32  # Original was 64
        self.out_conv_dim = int(self.input_conv_dim / (2 ** 4))
        self.architecture = architecture
        self.isVae = isVae

        if self.architecture == "mlpnn":
            hidden_layers = [nnx.Linear(self.input_dim * self.input_dim, 1024, rngs=rngs, dtype=jnp.bfloat16)]
            for _ in range(n_layers):
                hidden_layers.append(nnx.Linear(1024, 1024, rngs=rngs, dtype=jnp.bfloat16))
            hidden_layers.append(nnx.Linear(1024, 256, rngs=rngs, dtype=jnp.bfloat16))
            self.hidden_layers = nnx.List(hidden_layers)
            self.latent = nnx.Linear(1024, lat_dim, rngs=rngs)

        elif self.architecture == "convnn":
            hidden_layers_conv = [nnx.Linear(self.input_dim * self.input_dim, self.input_conv_dim * self.input_conv_dim, rngs=rngs, dtype=jnp.bfloat16)]
            hidden_layers_conv.append(nnx.Conv(1, 4, kernel_size=(5, 5), strides=(2, 2), padding="SAME", rngs=rngs, dtype=jnp.bfloat16))
            hidden_layers_conv.append(nnx.Conv(4, 8, kernel_size=(5, 5), strides=(2, 2), padding="SAME", rngs=rngs, dtype=jnp.bfloat16))
            hidden_layers_conv.append(nnx.Conv(8, 8, kernel_size=(1, 1), strides=(1, 1), padding="SAME", rngs=rngs, dtype=jnp.bfloat16))
            hidden_layers_conv.append(nnx.Conv(8, 8, kernel_size=(1, 1), strides=(1, 1), padding="SAME", rngs=rngs, dtype=jnp.bfloat16))
            hidden_layers_conv.append(nnx.Conv(8, 16, kernel_size=(3, 3), strides=(2, 2), padding="SAME", rngs=rngs, dtype=jnp.bfloat16))
            hidden_layers_conv.append(nnx.Conv(16, 16, kernel_size=(1, 1), strides=(1, 1), padding="SAME", rngs=rngs, dtype=jnp.bfloat16))
            hidden_layers_conv.append(nnx.Conv(16, 16, kernel_size=(1, 1), strides=(1, 1), padding="SAME", rngs=rngs, dtype=jnp.bfloat16))
            hidden_layers_conv.append(nnx.Conv(16, 16, kernel_size=(3, 3), strides=(2, 2), padding="SAME", rngs=rngs, dtype=jnp.bfloat16))
            self.hidden_layers_conv = nnx.List(hidden_layers_conv)

            hidden_layers_linear = [nnx.Linear(16 * self.out_conv_dim * self.out_conv_dim, 256, rngs=rngs, dtype=jnp.bfloat16)]
            for _ in range(3):
                hidden_layers_linear.append(nnx.Linear(256, 256, rngs=rngs, dtype=jnp.bfloat16))

            hidden_layers_linear.append(nnx.Linear(256, 256, rngs=rngs, dtype=jnp.bfloat16))
            for _ in range(2):
                hidden_layers_linear.append(nnx.Linear(256, 256, rngs=rngs, dtype=jnp.bfloat16))

            self.hidden_layers_linear = nnx.List(hidden_layers_linear)

            if isVae:
                self.mean_x = nnx.Linear(256, lat_dim, rngs=rngs)
                self.logstd_x = logstd_head(256, lat_dim, rngs=rngs)
            else:
                self.latent = nnx.Linear(256, lat_dim, rngs=rngs)

        else:
            raise ValueError("Architecture not supported. Implemented architectures are: mlpnn / convnn")

    def sample_gaussian(self, mean, logstd, *, rngs):
        return jnp.exp(logstd) * jnr.normal(rngs, shape=mean.shape) + mean

    def __call__(self, x, return_last=False, *, rngs=None):
        if self.architecture == "mlpnn":
            x = rearrange(x, 'b h w c -> b (h w c)')

            for layer in self.hidden_layers:
                # if layer.in_features != layer.out_features:
                #     x = nnx.leaky_relu(layer(x))
                # else:
                #     x = nnx.leaky_relu(x + layer(x))
                x = nnx.leaky_relu(layer(x))

        elif self.architecture == "convnn":
            x = rearrange(x, 'b h w c -> b (h w c)')

            x = nnx.relu(self.hidden_layers_conv[0](x))

            x = rearrange(x, 'b (h w c) -> b h w c', h=self.input_conv_dim, w=self.input_conv_dim, c=1)

            for layer in self.hidden_layers_conv[1:]:
                if layer.in_features != layer.out_features:
                    x = nnx.relu(layer(x))
                else:
                    aux = layer(x)
                    if aux.shape[1] == x.shape[1]:
                        x = nnx.relu(x + aux)
                    else:
                        x = nnx.relu(aux)

            x = rearrange(x, 'b h w c -> b (h w c)')

            for layer in self.hidden_layers_linear:
                x = nnx.relu(layer(x))

        if return_last:
            return x
        else:
            if self.isVae:
                mean = self.mean_x(x)
                logstd = jnp.clip(self.logstd_x(x), -4.0, 4.0)
                sample = self.sample_gaussian(mean, logstd, rngs=rngs) if rngs is not None else mean
                return sample, mean, logstd
            else:
                latent = self.latent(x)
                return latent

class EncoderTomo(nnx.Module):
    def __init__(self, input_dim, lat_dim=10, n_layers=3, isVae=False, *, rngs: nnx.Rngs):
        self.input_dim = input_dim
        self.isVae = isVae

        hidden_layers = [Linear(self.input_dim, 1024, rngs=rngs, dtype=jnp.bfloat16)]
        for _ in range(n_layers):
            hidden_layers.append(Linear(1024, 1024, rngs=rngs, dtype=jnp.bfloat16))
        hidden_layers.append(Linear(1024, 256, rngs=rngs, dtype=jnp.bfloat16))
        for _ in range(2):
            hidden_layers.append(Linear(256, 256, rngs=rngs, dtype=jnp.bfloat16))
        self.hidden_layers = nnx.List(hidden_layers)
        self.latent = Linear(256, lat_dim, rngs=rngs)

        if isVae:
            self.mean_x = Linear(256, lat_dim, rngs=rngs)
            self.logstd_x = Linear(256, lat_dim, rngs=rngs)
        else:
            self.latent = Linear(256, lat_dim, rngs=rngs)

    def sample_gaussian(self, mean, logstd, *, rngs):
        return jnp.exp(logstd) * jnr.normal(rngs, shape=mean.shape) + mean

    def __call__(self, x, return_last=False, *, rngs=None):
        for layer in self.hidden_layers:
            x = nnx.relu(layer(x))

        if return_last:
            return x
        else:
            if self.isVae:
                mean = self.mean_x(x)
                logstd = jnp.clip(self.logstd_x(x), -4.0, 4.0)
                sample = self.sample_gaussian(mean, logstd, rngs=rngs) if rngs is not None else mean
                return sample, mean, logstd
            else:
                latent = self.latent(x)
                return latent

class MultiEncoder(nnx.Module):
    def __init__(self, input_dim, lat_dim=10, n_layers=3, isVae=False, isTomo=False, *, rngs: nnx.Rngs):
        if isTomo:
            self.encoders = nnx.Dict({"encoder_exp": Encoder(input_dim, lat_dim, n_layers=3, rngs=rngs),
                                      "encoder_dec": EncoderTomo(100, lat_dim, n_layers=n_layers, rngs=rngs)})
        else:
            self.encoders = nnx.Dict({"encoder_exp": Encoder(input_dim, lat_dim, n_layers=3, rngs=rngs),
                                      "encoder_dec": Encoder(input_dim, lat_dim, n_layers=n_layers, rngs=rngs)})
        self.isVae = isVae
        if isVae:
            self.mean_x = nnx.Linear(256, lat_dim, rngs=rngs)
            self.logstd_x = logstd_head(256, lat_dim, rngs=rngs)
        else:
            self.latent = nnx.Linear(256, lat_dim, rngs=rngs)

        # Hidden layers latent space
        hidden_layers_latent = [Linear(256, 256, rngs=rngs, dtype=jnp.bfloat16)]
        for _ in range(2):
            hidden_layers_latent.append(Linear(256, 256, rngs=rngs, dtype=jnp.bfloat16))
        self.hidden_layers_latent = nnx.List(hidden_layers_latent)

        # Hidden layer refinement
        hidden_layers_refinement = [Linear(256, 256, rngs=rngs, dtype=jnp.bfloat16)]
        for _ in range(2):
            hidden_layers_refinement.append(Linear(256, 256, rngs=rngs, dtype=jnp.bfloat16))
        self.hidden_layers_refinement = nnx.List(hidden_layers_refinement)

        # Rigid registration of volumes
        self.rigid_6d_rotation = nnx.Linear(256, 6, rngs=rngs, kernel_init=nnx.initializers.zeros_init(), bias_init=nnx.initializers.zeros_init())
        self.rigid_shifts = nnx.Linear(256, 2, rngs=rngs, kernel_init=nnx.initializers.zeros_init(), bias_init=nnx.initializers.zeros_init())

    def sample_gaussian(self, mean, logstd, *, rngs):
        return jnp.exp(logstd) * jnr.normal(rngs, shape=mean.shape) + mean

    def __call__(self, x, encoder_id="encoder_exp", return_last=False, return_alignment_refinement=False, *,
                 rngs=None, mask=None):
        # Tomo stacks are embedded tilt by tilt and mean-pooled before the heads
        x = tilt_mean(lambda x: self.encoders[encoder_id](x, return_last=True), x, mask=mask)

        if return_alignment_refinement:
            x_ref = nnx.relu(x + self.hidden_layers_refinement[0](x))
            for layer in self.hidden_layers_refinement[1:]:
                x_ref = nnx.relu(x_ref + layer(x_ref))

            # Estimate rotations for volume registration
            rotations_6d = self.rigid_6d_rotation(x_ref)
            identity_6d = jnp.array([1., 0., 0., 0., 1., 0.])[None, ...].repeat(rotations_6d.shape[0], axis=0)
            rotations_6d = identity_6d + rotations_6d
            rotations_rigid = PoseDistMatrix.mode_rotmat(rotations_6d)

            # Estimate shifts for volume registration
            shifts_rigid = self.rigid_shifts(x_ref)

        for layer in self.hidden_layers_latent:
            x = nnx.leaky_relu(x + layer(x))
            # x = nnx.leaky_relu(layer(x))

        if self.isVae:
            mean = self.mean_x(x)
            logstd = jnp.clip(self.logstd_x(x), -4.0, 4.0)
            sample = self.sample_gaussian(mean, logstd, rngs=rngs) if rngs is not None else mean
            if return_last:
                if return_alignment_refinement:
                    return (sample, mean, logstd), (rotations_rigid, shifts_rigid), x
                else:
                    return (sample, mean, logstd), x
            else:
                if return_alignment_refinement:
                    return (sample, mean, logstd), (rotations_rigid, shifts_rigid)
                else:
                    return sample, mean, logstd
        else:
            latent = self.latent(x)
            if return_last:
                if return_alignment_refinement:
                    return latent, (rotations_rigid, shifts_rigid), x
                else:
                    return latent, x
            else:
                if return_alignment_refinement:
                    return latent, (rotations_rigid, shifts_rigid)
                else:
                    return latent


class FlowDecoder(nnx.Module):
    def __init__(self, latent_dim, total_voxels, coords, factor, L1=7, L2=7, values=None, rigid_gauge=False,
                 rigid_gauge_irls=3, basis_radius=1.0, patch_centres=None, patch_width=0.4, patch_rigidity=0.0, *, rngs: nnx.Rngs):
        self.coords = coords
        self.patch_rigidity = float(patch_rigidity) if patch_centres is not None else 0.0
        self.factor = factor
        self.basis_radius = basis_radius
        self.total_voxels = total_voxels
        self.rigid_gauge = rigid_gauge
        self.rigid_gauge_irls = int(rigid_gauge_irls)
        self.gauge_weights = jnp.ones(coords.shape[0]) if values is None else jnp.maximum(jnp.asarray(values, dtype=jnp.float32), 0.0)

        # Zernike3D basis on the rest positions, computed once in float64 (float32 polynomials break down above degree ~16)
        with jax.enable_x64(True):
            degrees = basisDegreeVectors(L1, L2)
            sph_coeffs, zernike_coeffs = precomputePolynomialsSph(L2), precomputePolynomialsZernike(L2, L1)
            coords64 = jnp.asarray(coords, jnp.float64)
            self.basis = jnp.concatenate([computeBasis(coords64, r=basis_radius, sph_coeffs=sph_coeffs, zernike_coeffs=zernike_coeffs,
                                                       degrees=degrees[s:s + 256]) for s in range(0, len(degrees), 256)]).astype(jnp.float32)
            if patch_centres is not None:
                # Same overall scale as the Zernike basis, so the coefficient heads behave alike
                scale = jnp.sqrt(jnp.mean(jnp.square(self.basis)))
                self.basis = (scale * patch_basis(coords64, jnp.asarray(patch_centres, jnp.float64), patch_width)).astype(jnp.float32)
                if self.patch_rigidity > 0.0:
                    # Per-patch weights (each column sums to one) and the inverse rest covariance of the affine fits
                    w = patch_weights(coords64, jnp.asarray(patch_centres, jnp.float64), patch_width)[0]
                    w = w / jnp.sum(w, axis=0, keepdims=True)
                    mx = w.T @ coords64
                    cxx = jnp.einsum("np,ni,nj->pij", w, coords64, coords64) - mx[:, :, None] * mx[:, None, :]
                    self.patch_weights, self.patch_cxx_inv = w.astype(jnp.float32), jnp.linalg.inv(cxx).astype(jnp.float32)

        # Graph from coordinates
        self.edge_index, self.edge_weights, self.consensus_distances, self.tau, _, _ = build_graph_from_coordinates(self.coords, k_spacing=4, k_knn=6, radius_factor=1.5)
        self.edge_weights = jnp.ones_like(self.edge_weights)

        # Coefficients layers
        hidden_layers_coeff = [Linear(latent_dim, 1024, rngs=rngs, dtype=jnp.bfloat16, use_bias=False)]
        for _ in range(3):
            hidden_layers_coeff.append(Linear(1024, 1024, rngs=rngs, dtype=jnp.bfloat16, use_bias=False))
        self.hidden_layers_coeff = nnx.List(hidden_layers_coeff)
        self.latent_x = Linear(1024, self.basis.shape[0], rngs=rngs, use_bias=False, kernel_init=jax.nn.initializers.normal(0.0001))
        self.latent_y = Linear(1024, self.basis.shape[0], rngs=rngs, use_bias=False, kernel_init=jax.nn.initializers.normal(0.0001))
        self.latent_z = Linear(1024, self.basis.shape[0], rngs=rngs, use_bias=False, kernel_init=jax.nn.initializers.normal(0.0001))

    def decode_coefficients(self, x):
        x = nnx.relu(self.hidden_layers_coeff[0](x))
        for layer in self.hidden_layers_coeff[1:]:
            x = nnx.relu(x + layer(x))
        return self.latent_x(x), self.latent_y(x), self.latent_z(x)

    def __call__(self, latent, coords, xsize, return_diagnostics=False):
        factor = 0.5 * xsize

        # Decode coefficients
        latent_x, latent_y, latent_z = self.decode_coefficients(latent)

        # Recover flow from basis
        Z = self.basis
        d_x = jnp.matmul(latent_x, Z)
        d_y = jnp.matmul(latent_y, Z)
        d_z = jnp.matmul(latent_z, Z)
        flow = jnp.stack([d_x, d_y, d_z], axis=-1)

        # Pin the field to the rigid-gauge frame so a pose error goes to the pose head
        rigid_fraction, rigid_drift = 0.0, 0.0
        if self.rigid_gauge or return_diagnostics:
            gauged, rigid_fraction = gauge_displacement_field(flow.astype(jnp.float32), coords, self.gauge_weights,
                                                              irls_iters=self.rigid_gauge_irls)
            rigid_drift = jnp.mean(jnp.sum(jnp.square(flow - gauged), axis=-1))
            if self.rigid_gauge:
                flow = gauged.astype(flow.dtype)
        flow = factor * flow

        if return_diagnostics:
            return flow, rigid_fraction, rigid_drift
        return flow


class PhysDecoder(nnx.Module):
    def __init__(self, xsize, lat_dim=10, *, rngs: nnx.Rngs):
        self.xsize = xsize

        # Gray level adjustment
        # self.imageAdjustment = ImageAdjustment(lat_dim=lat_dim, xsize=xsize, predict_value=True, rngs=rngs)

    def __call__(self, flow, x, coords, values, xsize, rotations, shifts, ctf, ctf_type, sigma):
        # Indices to coords
        factor = 0.5 * xsize
        coords = coords[None, ...]
        coords = factor * coords

        # Apply field
        coords = coords + flow

        # Rotate grid
        if rotations.ndim == 2:
            rotations = euler_matrix_batch(rotations[:, 0], rotations[:, 1], rotations[:, 2])
        coords =  jnp.matmul(coords, rearrange(rotations, "b r c -> b c r"))

        # Apply shifts
        coords = coords[..., :-1] - shifts[:, None, :] + factor

        # Scatter image
        B = flow.shape[0]
        c_sampling = jnp.stack([coords[..., 1], coords[..., 0]], axis=2)
        images = jnp.zeros((B, xsize, xsize), dtype=flow.dtype)

        bamp = values[None, ...]

        bposf = jnp.floor(c_sampling)
        bposi = bposf.astype(jnp.int32)
        bposf = c_sampling - bposf

        bamp0 = bamp * (1.0 - bposf[:, :, 0]) * (1.0 - bposf[:, :, 1])
        bamp1 = bamp * (bposf[:, :, 0]) * (1.0 - bposf[:, :, 1])
        bamp2 = bamp * (bposf[:, :, 0]) * (bposf[:, :, 1])
        bamp3 = bamp * (1.0 - bposf[:, :, 0]) * (bposf[:, :, 1])
        bamp = jnp.concat([bamp0, bamp1, bamp2, bamp3], axis=1)
        bposi = jnp.concat([bposi, bposi + jnp.array((1, 0)), bposi + jnp.array((1, 1)), bposi + jnp.array((0, 1))], axis=1)

        def scatter_img(image, bpos_i, bamp_i):
            return image.at[bpos_i[..., 0], bpos_i[..., 1]].add(bamp_i)

        images = jax.vmap(scatter_img)(images, bposi, bamp)

        # Gaussian filter (needed by forward interpolation)
        images = dm_pix.gaussian_blur(images[..., None], sigma, kernel_size=9)[..., 0]

        # Apply CTF (premultiplied images already carry one CTF)
        if ctf_type == "premultiplied":
            ctf = ctf * ctf
        if ctf_type in ["apply", "wiener", "squared", "premultiplied"]:
            images = ctfFilter(images, ctf, pad_factor=2)

        # Gray level adjustment
        # x_nc = jnp.squeeze(x)
        # if x_nc.ndim == 2:
        #     x_nc = x_nc[None, ...]
        # a, b = self.imageAdjustment(x_nc)
        # if a.ndim == 1:
        #     a, b = a[:, None, None], b[:, None, None]
        a, b = 1.0, 0.0

        return images, (a, b)

class Zernike3Deep(nnx.Module):

    @save_config
    def __init__(self, lat_dim, coords, values, xsize, sr, bank_size=1024, ctf_type="apply",
                 sigma=1.0, decoupling=False, isVae=False, L1=7, L2=7, isTomo=False, rigid_gauge=False,
                 rigid_gauge_irls=3, normalize_images=False, particle_radius=None, basis_radius=1.0, patch_centres=None,
                 patch_width=0.4, patch_rigidity=0.0, model_version=None, *, rngs: nnx.Rngs):
        super(Zernike3Deep, self).__init__()
        if model_version != ZERNIKE3DEEP_MODEL_VERSION:
            raise ValueError(f"This Zernike3Deep model was trained with an older, incompatible version "
                             f"(model version {model_version}, expected {ZERNIKE3DEEP_MODEL_VERSION}). Please retrain it.")
        factor = 0.5 * xsize
        self.xsize = xsize
        self.ctf_type = ctf_type
        self.sr = sr
        self.normalize_images = normalize_images
        self.particle_radius = particle_radius
        self.coords = (jnp.array(coords) - factor) / factor
        self.values = jnp.array(values)
        self.decoupling = decoupling if not isTomo else False
        self.isTomo = isTomo
        self.isVae = isVae
        self.sigma = nnx.Param(sigma)
        self.lat_dim = lat_dim
        self.encoder = MultiEncoder(self.xsize, lat_dim, n_layers=3, isVae=isVae, rngs=rngs, isTomo=isTomo) if decoupling or isTomo else Encoder(self.xsize, lat_dim, isVae=isVae, rngs=rngs)
        self.flow_decoder = FlowDecoder(lat_dim, coords.shape[0], self.coords, factor, L1=L1, L2=L2, values=values,
                                        rigid_gauge=rigid_gauge, rigid_gauge_irls=rigid_gauge_irls,
                                        basis_radius=basis_radius, patch_centres=patch_centres, patch_width=patch_width,
                                        patch_rigidity=patch_rigidity, rngs=rngs)
        self.phys_decoder = PhysDecoder(self.xsize, lat_dim=lat_dim, rngs=rngs)

        #### Memory bank for latent spaces ####
        self.bank_size = bank_size
        self.subset_size = min(2048, bank_size)

        self.memory_bank = nnx.Variable(
            jnp.zeros((self.bank_size, lat_dim))
        )
        self.memory_bank_ptr = nnx.Variable(
            jnp.zeros((1,), dtype=jnp.int32)
        )

    def particle_mask(self):
        """Soft circle mask: one inside the particle radius, 20 A raised-cosine edge outside it"""
        if self.particle_radius is None:
            return jnp.ones((self.xsize, self.xsize))
        r_out = min(self.particle_radius + 20.0 / self.sr, 0.5 * self.xsize)
        return soft_circular_mask(self.xsize, radius=r_out / self.xsize, edge_px=r_out - min(self.particle_radius, r_out))

    def prepare_images(self, x):
        x = standard_background_normalize(x, bg_radius=round(self.particle_radius)) if self.normalize_images else x
        return x * self.particle_mask()[..., None]

    def __call__(self, x, rngs=None, mask=None, **kwargs):
        x = self.prepare_images(x)
        if self.isVae:
            if self.decoupling:
                (sample, mean, _), (rotations, shifts) = self.encoder(x, "encoder_exp", return_last=False, return_alignment_refinement=True, rngs=rngs, mask=mask)
            else:
                (sample, mean, _), (rotations, shifts) = self.encoder(x, return_last=False, return_alignment_refinement=True, rngs=rngs, mask=mask)
            if kwargs.pop("gaussian_sample", False):
                latent = sample
            else:
                latent = mean
        else:
            if self.decoupling:
                latent, (rotations, shifts) = self.encoder(x, "encoder_exp", return_last=False, return_alignment_refinement=True, rngs=rngs, mask=mask)
            else:
                latent, (rotations, shifts) = self.encoder(x, return_last=False, return_alignment_refinement=True, rngs=rngs, mask=mask)
        if kwargs.pop("return_alignment_refinement", True):
            return latent, (rotations, shifts)
        else:
            return latent

    # --- Method for enqueuing to the memory bank ---
    def enqueue(self, keys_to_add):
        """Updates the memory bank and pointer using JIT-compatible operations."""
        ptr = self.memory_bank_ptr.get_value()[0]

        # Define the starting position for the update.
        # It must be a tuple with one index per dimension of the array.
        # Our memory_bank is 2D, so we need (start_row, start_column).
        start_indices = (ptr, 0)

        # Use `lax.dynamic_update_slice` instead of `.at[...].set(...)`
        self.memory_bank.value = jax.lax.dynamic_update_slice(
            self.memory_bank.get_value(), # 1. The original large array to be updated
            keys_to_add,                  # 2. The smaller array containing the new data
            start_indices                 # 3. The dynamic starting position
        )

        # The pointer update logic remains the same, as it's just arithmetic
        current_batch_size = keys_to_add.shape[0]
        self.memory_bank_ptr.value = jnp.array(
            [(ptr + current_batch_size) % self.bank_size]
        )

    def decode_image(self, x, labels, md, ctf_type=None, return_latent=False, corrupt_projection_with_ctf=False):
        # Precompute batch aligments
        euler_angles = md["euler_angles"][labels]

        # Precompute batch shifts
        shifts = md["shifts"][labels]

        # Precompute batch CTFs
        if self.ctf_type is not None:
            defocusU = md["ctfDefocusU"][labels]
            defocusV = md["ctfDefocusV"][labels]
            defocusAngle = md["ctfDefocusAngle"][labels]
            cs = md["ctfSphericalAberration"][labels]
            kv = md["ctfVoltage"][labels][0]
            weights = [md[k][labels] if self.ctf_type == "premultiplied" and k in md else None for k in ("preExposure", "ctfScaleFactor")]
            ctf = computeCTF(defocusU, defocusV, defocusAngle, cs, kv,
                             self.sr, [2 * self.xsize, int(2 * 0.5 * self.xsize + 1)],
                             x.shape[0], True, *weights)
        else:
            ctf = jnp.ones([x.shape[0], 2 * self.xsize, int(2.0 * 0.5 * self.xsize + 1)], dtype=x.dtype)

        if x.ndim == 4:
            if self.ctf_type == "precorrect":
                # Wiener filter
                x = wiener2DFilter(x[..., 0], ctf)[..., None]

            # Encode images
            latent, (rotations_rigid, shifts_rigid) = self(x, return_alignment_refinement=True)
        else:
            latent = x

        # Get rotation matrices
        if euler_angles.ndim == 2:
            rotations = euler_matrix_batch(euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2])
        else:
            rotations = euler_angles

        # Decode flow field
        flow = self.flow_decoder(latent, self.coords, self.xsize)

        # Consider alignments if needed
        if x.ndim == 4:
            # Consider refinement and rigid registration alignments
            rotations = jnp.matmul(rotations, rotations_rigid)
            shifts = shifts + shifts_rigid

        # Check if CTF corruption is needed
        if not corrupt_projection_with_ctf:
            ctf_type = None

        # Generate projections
        images_corrected, _ = self.phys_decoder(flow, x, self.coords, self.values, self.xsize, rotations, shifts, ctf, ctf_type, self.sigma.get_value())

        if return_latent:
            return images_corrected, latent
        else:
            return images_corrected

    def decode_volume(self, x, filter=True, sigma=None):
        sigma = self.sigma.get_value() if sigma is None else sigma
        if x.ndim == 1:
            x = x[None, ...]

        # Get deformation field
        field = self.flow_decoder(x, self.coords, self.xsize)

        # Deformed coords
        factor = 0.5 * self.xsize
        coords = (factor * self.coords[None, ...] + field) + factor

        # Place values on grids
        grids = jnp.zeros((x.shape[0], self.xsize, self.xsize, self.xsize))

        # Scatter volume
        bposf = jnp.floor(coords)
        bposi = bposf.astype(jnp.int32)
        bposf = coords - bposf

        bamp0 = self.values[None, ...] * (1.0 - bposf[:, :, 0]) * (1.0 - bposf[:, :, 1]) * (1.0 - bposf[:, :, 2])
        bamp1 = self.values[None, ...] * (bposf[:, :, 0]) * (1.0 - bposf[:, :, 1]) * (1.0 - bposf[:, :, 2])
        bamp2 = self.values[None, ...] * (1.0 - bposf[:, :, 0]) * (bposf[:, :, 1]) * (1.0 - bposf[:, :, 2])
        bamp3 = self.values[None, ...] * (1.0 - bposf[:, :, 0]) * (1.0 - bposf[:, :, 1]) * (bposf[:, :, 2])
        bamp4 = self.values[None, ...] * (1.0 - bposf[:, :, 0]) * (bposf[:, :, 1]) * (bposf[:, :, 2])
        bamp5 = self.values[None, ...] * (bposf[:, :, 0]) * (1.0 - bposf[:, :, 1]) * (bposf[:, :, 2])
        bamp6 = self.values[None, ...] * (bposf[:, :, 0]) * (bposf[:, :, 1]) * (1.0 - bposf[:, :, 2])
        bamp7 = self.values[None, ...] * (bposf[:, :, 0]) * (bposf[:, :, 1]) * (bposf[:, :, 2])

        bamp = jnp.concat([bamp0, bamp1, bamp2, bamp3, bamp4, bamp5, bamp6, bamp7], axis=1)
        bposi = jnp.concat(
            [bposi, bposi + jnp.array((1, 0, 0)), bposi + jnp.array((0, 1, 0)), bposi + jnp.array((0, 0, 1)),
             bposi + jnp.array((0, 1, 1)), bposi + jnp.array((1, 0, 1)), bposi + jnp.array((1, 1, 0)),
             bposi + jnp.array((1, 1, 1))], axis=1)

        def scatter_volume(vol, bpos_i, bamp_i):
            return vol.at[bpos_i[..., 2], bpos_i[..., 1], bpos_i[..., 0]].add(bamp_i)

        grids = jax.vmap(scatter_volume, in_axes=(0, 0, 0))(grids, bposi, bamp)

        # Filter volume
        if filter:
            grids = jax.vmap(low_pass_3d, in_axes=(0, None))(grids, sigma)

        return grids

    def decode_field(self, x):
        if x.ndim == 4:
            x, _ = self(x)

        flow = self.flow_decoder(x, self.coords, self.xsize) / self.flow_decoder.factor
        return flow, self.coords

@partial(jax.jit, static_argnames=("do_update", "pose_refine_reg", "pose_refine_max_angle", "shift_refine_reg",
                                   "shift_refine_max", "rigid_drift_lambda", "per_image_contrast", "strain_penalty", "probe",
                                   "decoupling_lambda", "nested_dropout"))
def train_step_zernike3deep(graphdef, state, x, labels, md, key, do_update=True, graph_lambda=1.0,
                            pose_refine_reg=0.1, pose_refine_max_angle=8.0, shift_refine_reg=0.1, shift_refine_max=4.0,
                            rigid_drift_lambda=1.0, per_image_contrast="off", kl_lambda=0.0, strain_penalty="huber", probe=None,
                            decoupling_lambda=1e-4, nested_dropout=0.0, noise_invariance_lambda=0.0, noise_filter=None):
    model, optimizer, optimizer_grays = nnx.merge(graphdef, state)
    distributions_key, choice_key, random_pose_key, nested_key, noise_key, key = jax.random.split(key, 6)

    strain_loss = calculate_bounded_strain_loss if strain_penalty == "bounded" else calculate_strain_loss
    calculate_strain_loss_batch = jax.vmap(strain_loss, in_axes=(0, None, None, None))
    calculate_repulsion_loss_batch = jax.vmap(calculate_repulsion_loss, in_axes=(0, None, None))

    def loss_fn(model, x):
        x_raw = x
        x = model.prepare_images(x)

        # Encode latent E(z)
        if model.isVae:
            if model.decoupling:
                (sample, latent, logstd), (rotations_rigid, shifts_rigid), prev_layer_out = model.encoder(x, "encoder_exp", return_last=True, return_alignment_refinement=True, rngs=distributions_key)
            elif model.isTomo:
                (sample, latent, logstd), prev_layer_out = model.encoder(subtomogram_label, "encoder_dec", return_last=True)
                (_, latent_1, _), (rotations_rigid, shifts_rigid), prev_layer_out_random = model.encoder(x, "encoder_exp", return_last=True, return_alignment_refinement=True, rngs=distributions_key, mask=mask)
            else:
                (sample, latent, logstd), (rotations_rigid, shifts_rigid) = model.encoder(x, return_alignment_refinement=True, rngs=distributions_key)
        else:
            if model.decoupling:
                latent, (rotations_rigid, shifts_rigid), prev_layer_out = model.encoder(x, "encoder_exp", return_last=True, return_alignment_refinement=True, rngs=distributions_key)
            elif model.isTomo:
                latent, prev_layer_out = model.encoder(subtomogram_label, "encoder_dec", return_last=True)
                latent_1, (rotations_rigid, shifts_rigid), prev_layer_out_random = model.encoder(x, "encoder_exp", return_last=True, return_alignment_refinement=True, rngs=distributions_key, mask=mask)
            else:
                latent, (rotations_rigid, shifts_rigid) = model.encoder(x, return_alignment_refinement=True, rngs=distributions_key)

        if probe == "encoder_data":
            rotations_rigid, shifts_rigid = jax.lax.stop_gradient((rotations_rigid, shifts_rigid))

        # Decode flow field
        z_dec = sample if model.isVae else latent
        if nested_dropout > 0.0:
            z_dec = z_dec * nested_dropout_mask(nested_key, z_dec.shape, z_dec.shape[-1], nested_dropout)
        flow, rigid_fraction, rigid_drift = model.flow_decoder(z_dec, model.coords, model.xsize, return_diagnostics=True)

        # Get rotation matrices
        if euler_angles.ndim == 2:
            rotations = euler_matrix_batch(euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2])
        else:
            rotations = euler_angles
        rotations = rotations.reshape(batch_shape + (3, 3))

        # Refine angular alignment
        rotations_refined = jnp.matmul(rotations, per_particle(rotations_rigid, rotations))
        shifts_refined = shifts + per_particle(shifts_rigid, shifts)

        # Priors on the pose refinement
        cos_theta_rigid = jnp.clip((jnp.trace(rotations_rigid, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
        cos_deadzone = jnp.cos(jnp.deg2rad(pose_refine_max_angle))
        pose_refine_loss = jnp.mean(nnx.relu((1.0 - cos_theta_rigid) - (1.0 - cos_deadzone)))

        # Priors on the in-plane shifts
        shifts_sq = jnp.sum(jnp.square(shifts_rigid), axis=-1)
        shift_refine_loss = jnp.mean(nnx.relu(shifts_sq - shift_refine_max ** 2))

        def render_loss(x, rotations_refined, shifts_refined, ctf):
            # Generate projections
            images_corrected, (a, b) = model.phys_decoder(flow, x, model.coords, model.values, model.xsize, rotations_refined, shifts_refined, ctf, model.ctf_type, model.sigma.get_value())

            # Losses (the prediction gets the same particle mask as the data)
            images_corrected = jnp.squeeze(images_corrected * model.particle_mask())
            x = jnp.squeeze(x)

            # Consider CTF if Wiener or Squared mode (only for loss)
            if model.ctf_type == "wiener":
                x_loss = wiener2DFilter(x, ctf, pad_factor=2)
                images_corrected_loss = wiener2DFilter(images_corrected, ctf, pad_factor=2)
            elif model.ctf_type == "squared":
                x_loss = ctfFilter(x, ctf, pad_factor=2)
                images_corrected_loss = ctfFilter(images_corrected, ctf, pad_factor=2)
            else:
                x_loss = x
                images_corrected_loss = images_corrected

            images_corrected_loss = match_per_image_contrast(images_corrected_loss, x_loss, mode=per_image_contrast)

            recon_loss = mse(images_corrected_loss[..., None], x_loss[..., None])
            return recon_loss, images_corrected, explained_variance(images_corrected_loss, x_loss)

        # Scanned over the tilts of tomo stacks (one tilt materialized at a time); a plain call for SPA
        recon_loss, images_corrected, signal = tilt_mean(render_loss, x, rotations_refined, shifts_refined, ctf, mask=mask)
        recon_loss, signal = recon_loss.mean(), jnp.mean(signal)
        recons_loss_all = recon_loss

        if model.isVae:
            # KL divergence loss
            kl_loss = -0.5 * jnp.sum(1. + 2. * logstd - jnp.square(jnp.exp(logstd)) - jnp.square(latent))
        else:
            kl_loss = 0.0

        # Graph based loss
        consensus_distances = model.flow_decoder.consensus_distances
        deformed_positions = model.coords + flow / (0.5 * model.xsize)
        radius_graph = model.flow_decoder.edge_index
        edge_weights = model.flow_decoder.edge_weights
        loss_strain, strain = calculate_strain_loss_batch(deformed_positions, radius_graph,
                                                          consensus_distances, edge_weights)
        # Repulsion is per edge: it starts below half the consensus distance
        loss_repulsion = calculate_repulsion_loss_batch(deformed_positions, radius_graph, consensus_distances)
        loss_graph = (loss_strain + 0.01 * loss_repulsion).mean()
        if model.flow_decoder.patch_rigidity > 0.0:
            loss_graph += model.flow_decoder.patch_rigidity * jax.vmap(patch_rigidity_loss, in_axes=(0, None, None, None))(
                deformed_positions, model.coords, model.flow_decoder.patch_weights, model.flow_decoder.patch_cxx_inv).mean()
        strain_p95 = jax.lax.stop_gradient(jnp.percentile(strain, 95.0))

        # Centering loss
        cm = jnp.average(deformed_positions, weights=jnp.broadcast_to(model.values[None, ..., None], deformed_positions.shape), axis=1)
        loss_cm = jnp.linalg.norm(cm, axis=1).mean()

        # Local distance preservation
        if model.isVae:
            flow_mean = model.flow_decoder(latent, model.coords, model.xsize)
            deformed_positions_mean = model.coords + flow_mean / (0.5 * model.xsize)
            loss_dp = jnp.abs(model.values[None, ..., None] * deformed_positions
                              - model.values[None, ..., None] * deformed_positions_mean).mean()
        else:
            loss_dp = 0.0

        # Decoupling
        if model.decoupling or model.isTomo:
            if not model.isTomo:
                rotations_random_matrix = euler_matrix_batch(rotations_random[:, 0], rotations_random[:, 1], rotations_random[:, 2])
                rotations_random_refined = jnp.matmul(rotations_random_matrix, jax.lax.stop_gradient(rotations_rigid))
                shifts_random_refined = jnp.zeros_like(shifts_refined)
                images_random, _ = model.phys_decoder(flow, x, model.coords, model.values, model.xsize, rotations_random_refined,
                                                      shifts_random_refined, ctf_random, model.ctf_type, model.sigma.get_value())
                images_random = images_random * model.particle_mask()
                if model.isVae:
                    (_, latent_1, _), prev_layer_out_random = model.encoder(images_corrected[..., None], "encoder_dec",
                                                                           return_last=True, return_alignment_refinement=False, rngs=distributions_key)
                    (_, latent_2, _) = model.encoder(images_random[..., None], "encoder_dec", return_alignment_refinement=False, rngs=distributions_key)
                else:
                    latent_1, prev_layer_out_random = model.encoder(images_corrected[..., None], "encoder_dec",
                                                                   return_last=True, return_alignment_refinement=False, rngs=distributions_key)
                    latent_2 = model.encoder(images_random[..., None], "encoder_dec", return_alignment_refinement=False, rngs=distributions_key)
                decoupling_loss = (jnp.mean(jnp.square(latent - latent_1), axis=-1).mean() +
                                   jnp.mean(jnp.square(latent - latent_2), axis=-1).mean() +
                                   jnp.mean(jnp.square(prev_layer_out - prev_layer_out_random), axis=-1).mean())
            else:
                decoupling_loss = (jnp.mean(jnp.square(latent - latent_1), axis=-1).mean() +
                                   jnp.mean(jnp.square(prev_layer_out - prev_layer_out_random), axis=-1).mean())

            random_indices = jnr.choice(choice_key, a=jnp.arange(model.bank_size), shape=(model.subset_size,),
                                        replace=False)
            memory_bank_subset = model.memory_bank[random_indices]

            dist = jnp.pow(latent[:, None, :] - memory_bank_subset, 2.).sum(axis=-1)
            dist_nn, _ = jax.lax.approx_min_k(dist, k=10, recall_target=0.95)
            dist_fn, _ = jax.lax.approx_max_k(dist, k=10, recall_target=0.95)

            # decoupling_loss += 1.0 * contrastive_ce_loss(dist_nn, dist_fn, reduction="mean", temperature=0.001)
            decoupling_loss += 1.0 * triplet_loss(dist_nn, dist_fn, reduction="mean", margin=0.01)

        else:
            decoupling_loss = 0.0

        # Noise invariance: 1 - per dim correlation with the latent of a second noise draw (scale-free, collapse scores 1)
        if noise_filter is not None and not model.isTomo:
            x_noisy = x_raw + colored_noise(noise_key, x_raw.shape[:-1], noise_filter)[..., None]
            latent_noisy = model(x_noisy, rngs=distributions_key, return_alignment_refinement=False)
            z_a, z_b = latent - jnp.mean(latent, axis=0), latent_noisy - jnp.mean(latent_noisy, axis=0)
            noise_corr = jnp.sum(z_a * z_b, axis=0) / jnp.sqrt(jnp.sum(z_a ** 2, axis=0) * jnp.sum(z_b ** 2, axis=0) + 1e-12)
            noise_inv_loss = jnp.mean(1.0 - noise_corr)
        else:
            noise_inv_loss = 0.0

        loss = (recons_loss_all + kl_lambda * kl_loss + decoupling_lambda * decoupling_loss + graph_lambda * loss_graph + 0.01 * loss_dp + 0.01 * loss_cm
                + pose_refine_reg * pose_refine_loss + shift_refine_reg * shift_refine_loss + rigid_drift_lambda * rigid_drift
                + noise_invariance_lambda * noise_inv_loss)

        if probe in ("data", "encoder_data"):
            loss = recons_loss_all
        elif probe == "prior":
            loss = loss_graph
        elif probe == "noise":
            loss = noise_inv_loss

        theta_deg = jnp.rad2deg(jnp.arccos(jnp.clip(cos_theta_rigid, -1.0 + 1e-6, 1.0 - 1e-6)))
        disp_A = jnp.linalg.norm(flow, axis=-1) * model.sr
        metrics = {"pose_angle_deg": jnp.mean(theta_deg),
                   "shift_norm_px": jnp.mean(jnp.sqrt(shifts_sq + 1e-8)),
                   "rigid_fraction": rigid_fraction,
                   "deformation_A": jnp.mean(disp_A),
                   "deformation_p99_A": jnp.percentile(disp_A, 99.0),
                   "strain_p95": strain_p95,
                   "signal": signal,
                   "latent_std": jnp.mean(jnp.std(latent, axis=0)),
                   "latent_max": jnp.max(jnp.abs(latent)),
                   "noise_inv": noise_inv_loss}
        return loss, (recon_loss, latent, jax.lax.stop_gradient(metrics))

    # Tomo stacks carry a tilt axis: x is (B, T, H, W, 1) and labels (B, T)
    mask, labels = tilt_mask(labels)
    batch_shape, labels = x.shape[:-3], labels.reshape(-1)

    if model.isTomo:
        subtomogram_label = md["sinusoidal_subtomo"][md["subtomo_labels"][labels] - 1].reshape(batch_shape + (-1,))[:, 0]

    params = nnx.All(nnx.Param, (nnx.PathContains('encoder'), nnx.PathContains('flow_decoder')))
    params_grays = nnx.All(nnx.Param, nnx.PathContains('phys_decoder'))

    # Precompute batch aligments
    euler_angles = md["euler_angles"][labels]

    # Precompute batch shifts
    shifts = md["shifts"][labels].reshape(batch_shape + (2,))

    # Precompute batch CTFs
    if model.ctf_type is not None:
        defocusU = md["ctfDefocusU"][labels]
        defocusV = md["ctfDefocusV"][labels]
        defocusAngle = md["ctfDefocusAngle"][labels]
        cs = md["ctfSphericalAberration"][labels]
        kv = md["ctfVoltage"][labels][0]
        weights = [md[k][labels] if model.ctf_type == "premultiplied" and k in md else None for k in ("preExposure", "ctfScaleFactor")]
        ctf = computeCTF(defocusU, defocusV, defocusAngle, cs, kv,
                         model.sr, [2 * model.xsize, int(2 * 0.5 * model.xsize + 1)],
                         labels.shape[0], True, *weights)
    else:
        ctf = jnp.ones([labels.shape[0], 2 * model.xsize, int(2.0 * 0.5 * model.xsize + 1)], dtype=x.dtype)
    ctf = ctf.reshape(batch_shape + ctf.shape[1:])

    if model.ctf_type == "precorrect":
        # Wiener filter
        x = wiener2DFilter(jnp.squeeze(x), ctf)[..., None]

    # Prepare data for decoupling encoder
    rotations_random = jnr.choice(random_pose_key, euler_angles, axis=0, shape=(labels.shape[0],), replace=False)
    if model.ctf_type == "apply":
        defocusU = jnr.choice(random_pose_key, defocusU, axis=0, shape=(labels.shape[0],), replace=False)
        defocusV = jnr.choice(random_pose_key, defocusV, axis=0, shape=(labels.shape[0],), replace=False)
        defocusAngle = jnr.choice(random_pose_key, defocusAngle, axis=0, shape=(labels.shape[0],), replace=False)
        ctf_random = computeCTF(defocusU, defocusV, defocusAngle, cs, kv,
                                model.sr, [2 * model.xsize, int(2 * 0.5 * model.xsize + 1)],
                                labels.shape[0], True)
    else:
        ctf_random = jnp.ones([labels.shape[0], 2 * model.xsize, int(2.0 * 0.5 * model.xsize + 1)], dtype=x.dtype)

    if probe is not None:
        probe_path = 'encoder' if probe in ("encoder_data", "noise") else 'flow_decoder'
        probe_params = nnx.All(nnx.Param, nnx.PathContains(probe_path))
        grads = nnx.grad(lambda m, x: loss_fn(m, x)[0], argnums=nnx.DiffState(0, probe_params))(model, x)
        return jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree.leaves(grads)))
    grad_fn = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, (params, params_grays)), has_aux=True)
    (loss, (recon_loss, latent, metrics)), grads_combined = grad_fn(model, x)

    grads, grads_gray = grads_combined.split(params, params_grays)

    if do_update:
        optimizer.update(model, grads)
        optimizer_grays.update(model, grads_gray)

        # Update memory bank
        model.enqueue(latent)

        state = nnx.state((model, optimizer, optimizer_grays))

        return loss, recon_loss, metrics, state, key
    else:
        return loss, recon_loss


def main():
    import os
    import sys
    from tqdm import tqdm
    import random
    import numpy as np
    import argparse
    import shutil
    from xmipp_metadata.image_handler import ImageHandler
    import optax
    from contextlib import closing
    from hax.checkpointer import NeuralNetworkCheckpointer
    from hax.generators import MetaDataGenerator, extract_columns, NumpyGenerator
    from xmipp_metadata.metadata import XmippMetaData
    from hax.networks import train_step_zernike3deep, train_step_volume_adjustment, VolumeAdjustment
    from hax.metrics import JaxSummaryWriter, TrainingLogger
    from hax.programs import fit_volume, fit_volume_adaptive, adjust_weights_to_images
    from sklearn.cluster import KMeans
    # from hax.schedulers import CosineAnnealingScheduler

    from hax.cli import common_args as ca

    parser = argparse.ArgumentParser()
    ca.add_md(parser)
    ca.add_vol(parser, required=True, help="Volume to be warped toward the images")
    ca.add_mask(parser, help="Binary mask computed from volume enclosing all the mass to be moved. If not provided, the volume will be automatically masked for you")
    ca.add_load_images_to_ram(parser)
    ca.add_sr(parser)
    ca.add_ctf_type(parser, choices=ca.CTF_TYPE_CHOICES_PREMULTIPLIED)
    ca.add_lat_dim(parser)
    parser.add_argument("--L1", required=False, type=int, default=7,
                        help="Degree of Zernike3D radial component (increasing this value might help finding more localized motions at the expense of higher memory consumption)")
    parser.add_argument("--L2", required=False, type=int, default=7,
                        help="Degree of Zernike3D angular component (increasing this value might help finding more localized motions at the expense of higher memory consumption)")
    parser.add_argument("--basis", required=False, type=str, default="zernike", choices=["zernike", "patches"],
                        help=f"Deformation basis. {bcolors.ITALIC}zernike{bcolors.ENDC}: global Zernike3D polynomials ({bcolors.ITALIC}--L1{bcolors.ENDC}, {bcolors.ITALIC}--L2{bcolors.ENDC}); "
                             f"{bcolors.ITALIC}patches{bcolors.ENDC}: blended local affine patches over the Gaussians, more local motion per coefficient (e.g. domain motions around hinges).")
    parser.add_argument("--num_patches", required=False, type=int, default=30,
                        help=f"Number of patches of {bcolors.ITALIC}--basis patches{bcolors.ENDC} (4 coefficients per patch and axis).")
    parser.add_argument("--patch_width", required=False, type=float, default=0.4,
                        help=f"Width of the patch blending weights of {bcolors.ITALIC}--basis patches{bcolors.ENDC}, as a fraction of the mean spacing between patch centres.")
    parser.add_argument("--patch_rigidity", required=False, type=float, default=0.0,
                        help=f"Weight, relative to the edge strain, of a penalty on the stretch and shear of each patch of {bcolors.ITALIC}--basis patches{bcolors.ENDC} "
                             f"(Green strain of its local affine fit), so patches move rigidly. Part of the deformation prior scaled by {bcolors.ITALIC}--deformation_strength{bcolors.ENDC}; 0 disables it.")
    ca.add_mode(parser)
    parser.add_argument("--num_gaussians", required=False, type=int,
                        help=f"Number of Gaussians fitted to the reference volume before training. By default it is grown until the fit reaches FSC >= 0.5 on every populated shell (see {bcolors.ITALIC}--fit_resolution{bcolors.ENDC}).")
    parser.add_argument("--fit_resolution", required=False, type=float, default=None,
                        help=f"Resolution (in {bcolors.UNDERLINE}Angstrom{bcolors.ENDC}) the automatic Gaussian fit has to reproduce.")
    parser.add_argument("--rigid_gauge", required=False, type=str, default="core", choices=["core", "mass", "off"],
                        help=f"Remove the global rigid motion from the deformation field so pose errors go to the pose head. {bcolors.ITALIC}core{bcolors.ENDC}: frame fitted on the least-moving points; "
                             f"{bcolors.ITALIC}mass{bcolors.ENDC}: mass-weighted fit; {bcolors.ITALIC}off{bcolors.ENDC}: diagnostic only.")
    parser.add_argument("--rigid_drift_lambda", required=False, type=float, default=1.0,
                        help=f"Weight of the penalty on the rigid motion the gauge removes from the deformation field.")
    parser.add_argument("--pose_refine_reg", required=False, type=float, default=0.1,
                        help=f"Weight of the hinge penalising pose refinements beyond {bcolors.ITALIC}--pose_refine_max_angle{bcolors.ENDC}. Set to 0 to disable.")
    parser.add_argument("--pose_refine_max_angle", required=False, type=float, default=8.0,
                        help=f"Rotation (degrees) the pose refinement may apply freely; the excess is penalised with {bcolors.ITALIC}--pose_refine_reg{bcolors.ENDC}.")
    parser.add_argument("--shift_refine_reg", required=False, type=float, default=0.1,
                        help=f"Weight of the hinge penalising shift refinements beyond {bcolors.ITALIC}--shift_refine_max{bcolors.ENDC}. Set to 0 to disable.")
    parser.add_argument("--shift_refine_max", required=False, type=float, default=4.0,
                        help=f"Shift (pixels) the refinement may apply freely; the excess is penalised with {bcolors.ITALIC}--shift_refine_reg{bcolors.ENDC}.")
    parser.add_argument("--per_image_contrast", required=False, type=str, default="off", choices=["off", "relative", "absolute"],
                        help=f"Fit one contrast scale per image before the reconstruction loss. {bcolors.ITALIC}relative{bcolors.ENDC}: scales normalised to a unit batch mean; {bcolors.ITALIC}absolute{bcolors.ENDC}: raw least-squares scale.")
    parser.add_argument("--particle_diameter", required=False, type=float, default=None,
                        help=f"Particle diameter in A: background for {bcolors.ITALIC}--normalize_images{bcolors.ENDC} and soft circular mask of the images. Default: the extent of the mask.")
    parser.add_argument("--normalize_images", action='store_true',
                        help=f"Normalize each particle (zero mean, unit std in the background outside the particle) before the encoder, the loss and the contrast fit of the Gaussians.")
    parser.add_argument("--kl_lambda", required=False, type=float, default=0.,
                        help=f"Weight of the VAE KL divergence towards a standard normal prior (summed over the batch and the latent dimensions; "
                             f"1e-6 was the previous built-in value). 0 disables the VAE and uses a deterministic latent.")
    parser.add_argument("--deformation_strength", required=False, type=float, default=0.3,
                        help=f"Strength of the graph deformation priors (relative edge strain + repulsion) with respect to the reconstruction loss: "
                             f"after the first epoch, the prior weight is set once (then kept fixed) so its gradient on the decoder is this fraction of the reconstruction gradient. "
                             f"Lower for larger motions, higher for stiffer ones, 0 disables it.")
    parser.add_argument("--nested_dropout", required=False, type=float, default=0.0,
                        help=f"Nested dropout on the decoded latent: each training sample keeps only its first k dimensions, k ~ Geometric(p), "
                             f"so the dimensions are ordered by importance (PCA-like). Typical 0.1 to 0.5; 0 disables it.")
    parser.add_argument("--noise_invariance_strength", required=False, type=float, default=0.0,
                        help=f"Strength of the penalty 1 - correlation, per latent dimension, between the latents of the image and of the image with a second draw "
                             f"of noise coloured like its background: after the first epoch, its weight is recalibrated every epoch "
                             f"so its encoder gradient is this fraction of the reconstruction one. Typical 0.1 to 0.5; 0 disables it.")
    parser.add_argument("--decoupling_lambda", required=False, type=float, default=1e-4,
                        help=f"Weight of the decoupling regularization that makes the latent invariant to pose and CTF.")
    parser.add_argument("--strain_penalty", required=False, type=str, default="huber", choices=["huber", "bounded"],
                        help=f"Penalty on the relative edge strain. {bcolors.ITALIC}huber{bcolors.ENDC}: grows without limit with the strain; "
                             f"{bcolors.ITALIC}bounded{bcolors.ENDC}: saturates, so domains stay rigid while a contact between them can open at a fixed cost.")
    ca.add_epochs(parser)
    ca.add_batch_size(parser)
    ca.add_learning_rate(parser)
    ca.add_dataset_split_fraction(parser)
    ca.add_output_path(parser)
    ca.add_logging_args(parser)
    ca.add_reload(parser,
                  help=f"Path to a folder containing an already saved neural network (useful to fine tune a previous network - predict from new data - "
                       f"{bcolors.WARNING}NOTE{bcolors.ENDC}: Since Zernike3Deep also learns a gray level adjustment, reload must be the path to a folder containing two additional "
                       f"folders called: {bcolors.UNDERLINE}Zernike3Deep{bcolors.ENDC} and {bcolors.UNDERLINE}Gaussian_volume_fitting{bcolors.ENDC})")
    parser.add_argument("--refit_reference", action='store_true',
                        help=f"With {bcolors.ITALIC}--reload{bcolors.ENDC} in train mode: fit the Gaussians to {bcolors.ITALIC}--vol{bcolors.ENDC} (e.g. a MoDART map) and fine tune the reloaded "
                             f"network on them.")
    ca.add_ssd_scratch_folder(parser)
    args = ca.parse_with_config(parser)

    # Check that training and validation fractions add up to one
    ca.validate_dataset_split_fraction(args.dataset_split_fraction)

    # Ensure the output path exists for every mode
    os.makedirs(args.output_path, exist_ok=True)

    # Preprocess volume (and mask)
    vol = ImageHandler(args.vol).getData()

    if args.mask is not None:
        mask = ImageHandler(args.mask).getData()
    else:
        mask = ImageHandler(args.vol).generateMask(boxsize=64)
        ImageHandler().write(mask, os.path.join(args.output_path, "mask.mrc"))

    # Particle radius in pixels: --particle_diameter, or the farthest mask voxel from the box centre
    box_size = vol.shape[0]
    if args.particle_diameter is not None:
        particle_radius = 0.5 * args.particle_diameter / args.sr
    else:
        inside = np.argwhere(np.asarray(mask) > 0.5)
        particle_radius = (float(np.linalg.norm(inside - 0.5 * np.asarray(mask.shape), axis=1).max()) * box_size / mask.shape[0]
                           if inside.size else 0.5 * box_size)
    particle_radius = min(particle_radius, 0.5 * box_size)

    # # If exists, clean MMAP
    # if mmap and os.path.isdir(os.path.join(mmap_output_dir, "images_mmap")):
    #     shutil.rmtree(os.path.join(mmap_output_dir, "images_mmap"))

    # Prepare metadata
    isTomo = XmippMetaData(args.md).isTomo
    generator = MetaDataGenerator(args.md, mode="tomo" if isTomo else None)
    md_columns = extract_columns(generator.md)

    # Add sinusoidal tomo labels
    if isTomo:
        md_columns["sinusoidal_subtomo"] = generator.sinusoid_table
    n_items = len(np.unique(md_columns["subtomo_labels"])) if isTomo else len(generator.md)  # tomo stacks are one item per particle

    # Prepare grain dataset
    if not args.load_images_to_ram and args.mode in ["train", "predict"]:
        mmap_output_dir = args.ssd_scratch_folder if args.ssd_scratch_folder is not None else args.output_path
        generator.prepare_grain_array_record(mmap_output_dir=mmap_output_dir, preShuffle=False, num_workers=4,
                                             precision=np.float16, group_size=1, shard_size=10000)
    else:
        mmap_output_dir = None

    # Random keys
    rng = jax.random.PRNGKey(random.randint(0, 2 ** 32 - 1))
    rng, choice_key, model_key = jax.random.split(rng, 3)

    # Reload network (with --refit_reference it is rebuilt below on the Gaussians of --vol)
    if args.reload is not None:
        reloaded = NeuralNetworkCheckpointer.load(os.path.join(args.reload, "Zernike3Deep"))
        if not (args.refit_reference and args.mode == "train"):
            zernike3deep = reloaded

    # Train network
    if args.mode == "train":

        # Prepare summary writer
        writer = JaxSummaryWriter(os.path.join(args.output_path, "Zernike3Deep_metrics"))

        # Projector help text in Tensorboard
        legend_projector = """
                <h3>WARNING: Images shown in projector</h3>
                <ul>
                    <li>The pose of the images shown in the projector is random and not related to the real pose of your data. 
                    Therefore, DO NOT consider this images as a representation on how poses are classified in the latent space.</li>
                    <li>WARNING: The projector tab does not update its data even if the Tensorboard page is refreshed. To update the latent 
                    spaces shown in the projector, please, restart completely the Tensorboard server and open it again in the browser.</li>
                </ul>
                """
        writer.add_text("Projector warning", legend_projector)

        if not "zernike3deep" in locals():
            fit_path = os.path.join(args.output_path, "Gaussian_volume_fitting")
            if not os.path.isdir(os.path.join(fit_path)):
                # Consensus volume
                if args.num_gaussians is not None:
                    model, _, _ = fit_volume(vol * mask, mask=mask, iterations=5000, learning_rate=0.001,
                                             n_init=args.num_gaussians, fixed_gaussians=True)
                else:
                    model, _ = fit_volume_adaptive(vol * mask, mask, args.sr,
                                                   resolution=args.fit_resolution)

                # Adjust to images
                model, _ = adjust_weights_to_images(model, args.md, mmap_output_dir, args.sr,
                                                    ctf_type=args.ctf_type, normalize=args.normalize_images)

                # Save model
                NeuralNetworkCheckpointer.save(model, fit_path)

                # Save volume
                vol = np.array(model(place_deltas=True))
                vol_splatted = np.array(model())
                ImageHandler().write(vol_splatted, os.path.join(args.output_path, "consensus_volume.mrc"), overwrite=True)
                ImageHandler().write(vol, os.path.join(args.output_path, "consensus_volume_deltas.mrc"), overwrite=True)
            else:
                model = NeuralNetworkCheckpointer.load(checkpoint_path=fit_path)
                vol = np.array(model(place_deltas=True))

            # Prepare network (Zernike3Deep)
            factor = 0.5 * vol.shape[0]
            coords = np.array(factor * model.means.get_value() + factor)
            coords = np.stack([coords[..., 2], coords[..., 1], coords[..., 0]], axis=1)
            values = np.array(jax.nn.relu(model.weights.get_value()))
            sigma = jax.nn.relu(model.sigma_param.get_value())
            # Zernike3D ball fitted to the Gaussians (normalized units), one sigma of margin
            basis_radius = float(np.linalg.norm((coords - factor) / factor, axis=1).max() + np.max(sigma) / factor)
            print(f"{bcolors.OKCYAN}Zernike3D basis radius: {basis_radius * factor * args.sr:.1f} A{bcolors.ENDC}")
            patch_centres = None
            if args.basis == "patches" and args.reload is None:
                patch_centres = KMeans(n_clusters=args.num_patches, n_init=10, random_state=0).fit(
                    (coords - factor) / factor, sample_weight=np.maximum(values, 1e-6)).cluster_centers_
                print(f"{bcolors.OKCYAN}Patch basis: {args.num_patches} patches ({4 * args.num_patches} coefficients per axis){bcolors.ENDC}")
            use_vae = args.kl_lambda != 0
            if not use_vae:
                print(f"\n{bcolors.WARNING}--kl_lambda is 0: disabling the VAE (using a deterministic latent).{bcolors.ENDC}")
            if args.reload is not None:
                # Architecture of the reloaded network, new reference, reloaded weights. The basis keeps its patch centres and
                # its ball (grown only if a new Gaussian falls outside it), so the reloaded coefficients keep their meaning
                config = {k: v for k, v in reloaded.config.items() if k != "_target_"}
                config.update(coords=coords, values=values, sigma=sigma, basis_radius=max(basis_radius, config.get("basis_radius", 1.0)))
                zernike3deep = Zernike3Deep(**config, rngs=nnx.Rngs(model_key))
                weights = nnx.Any(nnx.Param, nnx.BatchStat)
                source = dict(nnx.to_flat_state(nnx.state(reloaded, weights)))
                target = nnx.to_flat_state(nnx.state(zernike3deep, weights))
                # The Gaussian width belongs to the new fit
                kept = [p for p, v in target if p in source and source[p].shape == v.shape and p != ("sigma",)]
                nnx.update(zernike3deep, nnx.from_flat_state([(p, source[p] if p in kept else v) for p, v in target]))
                print(f"{bcolors.OKGREEN}Reference refitted ({coords.shape[0]} Gaussians); {len(kept)}/{len(target)} reloaded weight arrays kept{bcolors.ENDC}")
                del reloaded
            else:
                zernike3deep = Zernike3Deep(args.lat_dim, coords, values, vol.shape[0], args.sr,
                                            ctf_type=args.ctf_type, decoupling=True, isVae=use_vae, sigma=sigma,
                                            L1=args.L1, L2=args.L2, bank_size=1024, isTomo=isTomo,
                                            rigid_gauge=args.rigid_gauge != "off",
                                            rigid_gauge_irls=3 if args.rigid_gauge == "core" else 0,
                                            normalize_images=args.normalize_images, particle_radius=particle_radius,
                                            basis_radius=basis_radius, patch_centres=patch_centres, patch_width=args.patch_width,
                                            patch_rigidity=args.patch_rigidity, model_version=ZERNIKE3DEEP_MODEL_VERSION,
                                            rngs=nnx.Rngs(model_key))

        zernike3deep.train()

        # Resolve --batch_size auto from the peak memory of the train step
        if args.batch_size == "auto":
            from hax.utils import estimate_batch_size
            estimated = None
            if isTomo:
                print(f"{bcolors.WARNING}\nAutomatic batch size is not supported in Tomo mode; "
                      f"using a fixed batch size instead.{bcolors.ENDC}")
            else:
                params_probe = nnx.All(nnx.Param, (nnx.PathContains('encoder'), nnx.PathContains('flow_decoder')))
                params_grays_probe = nnx.All(nnx.Param, nnx.PathContains('phys_decoder'))
                probe_optimizer = nnx.Optimizer(zernike3deep, optax.adam(args.learning_rate), wrt=params_probe)
                probe_optimizer_grays = nnx.Optimizer(zernike3deep, optax.adam(args.learning_rate), wrt=params_grays_probe)
                probe_graphdef, probe_state = nnx.split((zernike3deep, probe_optimizer, probe_optimizer_grays))
                estimated = estimate_batch_size(probe_graphdef, probe_state, train_step_zernike3deep, md_columns, rng,
                                                (zernike3deep.xsize, zernike3deep.xsize, 1),
                                                step_kwargs=dict(do_update=True), max_batch=min(1024, n_items))
                del probe_optimizer, probe_optimizer_grays, probe_graphdef, probe_state
            args.batch_size = estimated if estimated is not None else 8
            if estimated is None:
                print(f"{bcolors.WARNING}Falling back to --batch_size {args.batch_size}.{bcolors.ENDC}")

        # Prepare data loader
        data_loader_train = generator.return_grain_dataset(batch_size=args.batch_size, shuffle="global_data_loader",
                                                           num_epochs=None, num_workers=-1, num_threads=1,
                                                           load_to_ram=args.load_images_to_ram, stack_tomo=isTomo)
        steps_per_epoch = int(n_items / args.batch_size)

        # Example of training data for Tensorboard (tomo stacks -> first tilt of each particle)
        x_example, labels_example = next(iter(data_loader_train))
        if x_example.ndim == 5:
            x_example, labels_example = x_example[:, 0], labels_example[:, 0]
        x_example = jax.vmap(min_max_scale)(x_example)
        writer.add_images("Training data batch", x_example, dataformats="NHWC")

        # Learning rate scheduler
        # total_steps = args.epochs * steps_per_epoch
        # lr_schedule = CosineAnnealingScheduler.getScheduler(peak_value=args.learning_rate, total_steps=total_steps,
        #                                                     warmup_frac=0.1, end_value=0.0, init_value=1e-5)

        # Optimizers (Zernike3Deep)
        params = nnx.All(nnx.Param, (nnx.PathContains('encoder'), nnx.PathContains('flow_decoder')))
        params_grays = nnx.All(nnx.Param, nnx.PathContains('phys_decoder'))
        optimizer = nnx.Optimizer(zernike3deep, optax.adam(args.learning_rate), wrt=params)
        optimizer_grays = nnx.Optimizer(zernike3deep, optax.adam(args.learning_rate), wrt=params_grays)  # TODO: Check if it is better to fix it to 1e-5 always
        graphdef, state = nnx.split((zernike3deep, optimizer, optimizer_grays))

        # Resume if checkpoint exists
        if os.path.isdir(os.path.join(args.output_path, "Zernike3Deep_CHECKPOINT")):
            graphdef, state, resume_epoch = NeuralNetworkCheckpointer.load_intermediate(os.path.join(args.output_path, "Zernike3Deep_CHECKPOINT"),
                                                                                        optimizer, optimizer_grays)
            print(f"{bcolors.WARNING}\nCheckpoint detected: resuming training from epoch {resume_epoch}{bcolors.ENDC}")
        else:
            resume_epoch = 0

        # Jitted functions to improve performance
        @partial(jax.jit, static_argnames=["ctf_type", "return_latent", "corrupt_projection_with_ctf"])
        def zernike3deep_decode_image(graphdef, state, x, labels, md, ctf_type=None, return_latent=False,
                                  corrupt_projection_with_ctf=False):
            model, _, _ = nnx.merge(graphdef, state)
            return model.decode_image(x, labels, md, ctf_type=ctf_type, return_latent=return_latent,
                                      corrupt_projection_with_ctf=corrupt_projection_with_ctf)

        @jax.jit
        def zernike3deep_decode_volume(graphdef, state, x):
            model, _, _ = nnx.merge(graphdef, state)
            return model.decode_volume(x)

        image_resize = jax.jit(jax.image.resize, static_argnames=("shape", "method"))

        def write_intermediate_volumes(volumes, out_dir, prefix):
            """Write the per-cluster intermediate volumes (runs on the logging thread)."""
            os.makedirs(out_dir, exist_ok=True)
            for idx, volume in enumerate(volumes, start=1):
                ImageHandler().write(volume, os.path.join(out_dir, f"{prefix}_{idx:02d}.mrc"), overwrite=True)

        # Logging cadence + background offload of the host-side logging work.
        logger = TrainingLogger(image_every=args.log_images_every,
                                landscape_every=args.log_landscape_every,
                                checkpoint_every=args.log_checkpoint_every,
                                steps_per_epoch=steps_per_epoch,
                                time_budget=args.log_time_budget,
                                background=not args.log_sync).start()

        # Training loop (Zernike3Deep)
        print(f"{bcolors.OKCYAN}\n###### Training variability... ######")

        i = resume_epoch
        graph_lambda = 0.0
        print(f"{bcolors.OKCYAN}Deformation prior: strength {args.deformation_strength:g} of the reconstruction gradient, "
              f"set once after the first epoch; the weight in use is reported as graph_lambda{bcolors.ENDC}")
        pbar = tqdm(range(resume_epoch * steps_per_epoch, args.epochs * steps_per_epoch), file=sys.stdout, ascii=" >=",
                    colour="green",
                    bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}")

        iter_data_loader_train = iter(data_loader_train)
        noise_filter, noise_lambda = None, 0.0
        if args.noise_invariance_strength > 0.0 and not zernike3deep.isTomo:
            background, noise_power = 1.0 - zernike3deep.particle_mask(), 0.0
            for _ in range(16):
                (x_n, _) = next(iter_data_loader_train)
                noise_power += background_noise_power(jnp.asarray(x_n[..., 0], jnp.float32), background) / 16
            noise_filter = noise_coloring_filter(noise_power)
        for total_steps in pbar:
            (x, labels) = next(iter_data_loader_train)

            if total_steps % steps_per_epoch == 0:
                total_loss = 0
                total_recon_loss = 0

                # For progress bar (TQDM)
                step = 1
                pbar.set_description(f"Epoch {int(total_steps / steps_per_epoch + 1)}/{args.epochs}")

                # Prior weight such that its decoder gradient is --deformation_strength times the reconstruction one
                # Calibrated once: recalibrating as the motion shrinks drives the weight up until the motion is gone
                if args.deformation_strength > 0 and i == 1:
                    norms = {"data": 0.0, "prior": 0.0}
                    for _ in range(max(1, min(PRIOR_CALIBRATION_BATCHES, steps_per_epoch // 10))):
                        (x_p, labels_p) = next(iter_data_loader_train)
                        for probe in norms:
                            norms[probe] += float(train_step_zernike3deep(
                                graphdef, state, x_p, labels_p, md_columns, rng, do_update=False,
                                per_image_contrast=args.per_image_contrast, strain_penalty=args.strain_penalty, probe=probe))
                    graph_lambda = args.deformation_strength * norms["data"] / max(norms["prior"], 5e-4 * norms["data"])

                # Noise invariance weight such that its encoder gradient is --noise_invariance_strength times the reconstruction one
                if noise_filter is not None and i >= 1:
                    norms = {"encoder_data": 0.0, "noise": 0.0}
                    for _ in range(max(1, min(PRIOR_CALIBRATION_BATCHES, steps_per_epoch // 10))):
                        (x_p, labels_p) = next(iter_data_loader_train)
                        for probe in norms:
                            norms[probe] += float(train_step_zernike3deep(
                                graphdef, state, x_p, labels_p, md_columns, rng, do_update=False,
                                per_image_contrast=args.per_image_contrast, strain_penalty=args.strain_penalty, probe=probe,
                                decoupling_lambda=args.decoupling_lambda, nested_dropout=args.nested_dropout, noise_filter=noise_filter))
                    noise_lambda = args.noise_invariance_strength * norms["encoder_data"] / max(norms["noise"], 5e-4 * norms["encoder_data"])

                # Log intermediate results at the end of the epoch
                if logger.should("images", i):
                    with logger.section():
                        # Get first 5 images from batch (tomo stacks -> tilt images)
                        x_for_tb = x[:5].reshape((-1,) + x.shape[-3:])
                        labels_for_tb = labels[:5].reshape(-1)

                        # Decode some images and some states
                        x_pred_intermediate, latents_intermediate = zernike3deep_decode_image(graphdef, state, x_for_tb,
                                                                                              labels_for_tb, md_columns,
                                                                                              ctf_type=args.ctf_type,
                                                                                              return_latent=True,
                                                                                              corrupt_projection_with_ctf=True)
                        x_pred_intermediate = jax.vmap(min_max_scale)(x_pred_intermediate[..., None])
                        # Decode one latent at a time to bound device memory
                        volumes_intermediate = np.stack([np.array(zernike3deep_decode_volume(graphdef, state, z[None, ...]))[0]
                                                         for z in latents_intermediate])

                    logger.submit(writer.add_images, "Predicted images batch", x_pred_intermediate,
                                  dataformats="NHWC")
                    logger.submit(writer.add_volumes_slices, volumes_intermediate)

                if logger.should("landscape", i):
                    with logger.section():
                        choice_key_use, choice_key = jax.random.split(choice_key, 2)
                        zernike3deep_intermediate, _, _ = nnx.merge(graphdef, state)
                        latents_intermediate = sample_bank(zernike3deep_intermediate.memory_bank.get_value(),
                                                           choice_key_use,
                                                           zernike3deep_intermediate.subset_size,
                                                           n_valid=total_steps * args.batch_size)

                        # Predict some heterogeneous volumes (one per cluster centre)
                        n_clusters = int(min(20, latents_intermediate.shape[0]))
                        kmeans = KMeans(n_clusters=n_clusters).fit(np.asarray(latents_intermediate))
                        decoded_centers = [np.array(zernike3deep_decode_volume(graphdef, state, center[None, ...]))[0]
                                           for center in kmeans.cluster_centers_]

                        latents_images = []
                        for start in range(0, latents_intermediate.shape[0], args.batch_size):
                            latents = latents_intermediate[start:start + args.batch_size]
                            random_labels = jnp.asarray(
                                np.random.randint(low=0, high=len(generator.md), size=(latents.shape[0],)),
                                dtype=jnp.int32)
                            x_pred_intermediate = zernike3deep_decode_image(graphdef, state, latents, random_labels,
                                                                            md_columns, ctf_type=None,
                                                                            return_latent=False,
                                                                            corrupt_projection_with_ctf=False)
                            x_pred_intermediate = \
                            image_resize(x_pred_intermediate[..., None], (latents.shape[0], 128, 128, 1),
                                         method="bilinear")[..., 0]
                            latents_images.append(np.asarray(x_pred_intermediate))
                        latents_images = np.concatenate(latents_images, axis=0)
                        latent_images_min = latents_images.min(axis=(1, 2), keepdims=True)
                        latent_images_max = latents_images.max(axis=(1, 2), keepdims=True)
                        latents_images = (latents_images - latent_images_min) / (latent_images_max - latent_images_min)
                        latents_intermediate = np.asarray(latents_intermediate)

                    logger.submit(write_intermediate_volumes, decoded_centers,
                                  os.path.join(args.output_path, "Intermediate_volumes"), "zernike3deep")
                    logger.submit(writer.add_embedding, latents_intermediate,
                                  label_img=latents_images[:, None, ...],
                                  tag="Zernike3Deep latent space", global_step=i)

                # Save checkpoint model
                if logger.should("checkpoint", i):
                    with logger.section():
                        NeuralNetworkCheckpointer.save_intermediate(graphdef, state,
                                                                    os.path.join(args.output_path, "Zernike3Deep_CHECKPOINT"),
                                                                    epoch=i, wait=False)

                i += 1

            loss, recon_loss, metrics, state, rng = train_step_zernike3deep(graphdef, state, x, labels, md_columns, rng,
                                                                            graph_lambda=graph_lambda,
                                                                            pose_refine_reg=args.pose_refine_reg,
                                                                            pose_refine_max_angle=args.pose_refine_max_angle,
                                                                            shift_refine_reg=args.shift_refine_reg,
                                                                            shift_refine_max=args.shift_refine_max,
                                                                            rigid_drift_lambda=args.rigid_drift_lambda,
                                                                            per_image_contrast=args.per_image_contrast,
                                                                            kl_lambda=args.kl_lambda,
                                                                            strain_penalty=args.strain_penalty,
                                                                            decoupling_lambda=args.decoupling_lambda,
                                                                            nested_dropout=args.nested_dropout,
                                                                            noise_invariance_lambda=noise_lambda,
                                                                            noise_filter=noise_filter)
            total_loss += loss
            total_recon_loss += recon_loss

            # Summary writer (training loss)
            if logger.should_log_scalars(step):
                mean_loss = float(total_loss) / step
                mean_recon_loss = float(total_recon_loss) / step

                writer.add_scalar('Training loss (Zernike3Deep)',
                                  mean_loss,
                                  i * steps_per_epoch + step)

                writer.add_scalars('Image loss (Zernike3Deep)',
                                   {"train": mean_recon_loss},
                                   i * steps_per_epoch + step)

                strain_p95 = float(metrics["strain_p95"])
                writer.add_scalars('Pose refinement (Zernike3Deep)',
                                   {"rotation (deg)": float(metrics["pose_angle_deg"]),
                                    "shift (px)": float(metrics["shift_norm_px"])},
                                   i * steps_per_epoch + step)
                writer.add_scalar('Decoder rigid fraction (Zernike3Deep)',
                                  float(metrics["rigid_fraction"]),
                                  i * steps_per_epoch + step)
                writer.add_scalars('Decoder deformation (A) (Zernike3Deep)',
                                   {"mean": float(metrics["deformation_A"]),
                                    "p99 (local)": float(metrics["deformation_p99_A"])},
                                   i * steps_per_epoch + step)
                writer.add_scalar('Edge strain p95 (Zernike3Deep)',
                                  strain_p95,
                                  i * steps_per_epoch + step)
                writer.add_scalars('Latent (Zernike3Deep)',
                                   {"std": float(metrics["latent_std"]),
                                    "max |z|": float(metrics["latent_max"])},
                                   i * steps_per_epoch + step)
                writer.add_scalar('Explained signal (Zernike3Deep)',
                                  float(metrics["signal"]),
                                  i * steps_per_epoch + step)
                writer.add_scalar('Deformation prior weight (Zernike3Deep)',
                                  float(graph_lambda),
                                  i * steps_per_epoch + step)
                if noise_filter is not None:
                    writer.add_scalars('Noise invariance (Zernike3Deep)',
                                       {"loss": float(metrics["noise_inv"]), "weight": float(noise_lambda)},
                                       i * steps_per_epoch + step)
                noise_str = f" | noise_inv={float(metrics['noise_inv']):.3f}/{noise_lambda:.1e}" if noise_filter is not None else ""

                # Progress bar update  (TQDM)
                pbar.set_postfix_str(f"loss={mean_loss:.5f} | recon_loss={mean_recon_loss:.5f} | pose={float(metrics['pose_angle_deg']):.2f}deg/{float(metrics['shift_norm_px']):.2f}px | rigid={float(metrics['rigid_fraction']):.3f} | def={float(metrics['deformation_A']):.2f}/{float(metrics['deformation_p99_A']):.1f}A(mean/p99){noise_str} | strain_p95={strain_p95:.3f} | signal={float(metrics['signal']):.2e} | graph_lambda={float(graph_lambda):.5f}")

            step += 1
            total_steps += 1

        zernike3deep, optimizer, optimizer_grays = nnx.merge(graphdef, state)

        # Example of predicted data for Tensorboard
        x_pred_example = zernike3deep_decode_image(graphdef, state, x_example, labels_example, md_columns, ctf_type=args.ctf_type, return_latent=False, corrupt_projection_with_ctf=True)
        x_pred_example = jax.vmap(min_max_scale)(x_pred_example[..., None])
        writer.add_images("Predicted images batch", x_pred_example, dataformats="NHWC")

        # Let the background logging thread and the asynchronous checkpoint write finish
        # before the process moves on.
        logger.close()
        NeuralNetworkCheckpointer.wait_for_pending()

        # Save model
        NeuralNetworkCheckpointer.save(zernike3deep, os.path.join(args.output_path, "Zernike3Deep"))

        # Remove checkpoint (only written every 5 epochs, so it may not exist)
        checkpoint_dir = os.path.join(args.output_path, "Zernike3Deep_CHECKPOINT")
        if os.path.isdir(checkpoint_dir):
            shutil.rmtree(checkpoint_dir)

    elif args.mode == "predict":

        # Rotations to Xmipp angles
        euler_from_matrix_batch = jax.vmap(jax.jit(euler_from_matrix))

        def xmippEulerFromMatrix(matrix):
            return -jnp.rad2deg(euler_from_matrix_batch(matrix))

        # Inference uses a fixed default batch size when auto
        if args.batch_size == "auto":
            args.batch_size = 8

        # Prepare data loader
        data_loader = generator.return_grain_dataset(batch_size=args.batch_size, shuffle=False, num_epochs=1,
                                                     num_workers=-1, load_to_ram=args.load_images_to_ram,
                                                     stack_tomo=isTomo)
        steps_per_epoch = int(np.ceil(n_items / args.batch_size))

        # Jitted prediction function
        predict_fn = jax.jit(zernike3deep.__call__)

        # Predict loop
        print(f"{bcolors.OKCYAN}\n###### Predicting Zernike3Deep latents... ######")

        pbar = tqdm(data_loader, desc=f"Progress", file=sys.stdout, ascii=" >=", colour="green", total=steps_per_epoch,
                    bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}")

        md_pred = generator.md
        md_pred[:, 'latent_space'] = np.asarray([",".join(np.char.mod('%f', item)) for item in np.zeros((len(md_pred), args.lat_dim))])
        for (x, labels) in pbar:
            # Tomo stacks: one prediction per particle, one metadata row per tilt image
            mask, labels_ctf = tilt_mask(jnp.asarray(labels))
            n_tilts, labels, labels_ctf = labels.size // x.shape[0], labels.reshape(-1), labels_ctf.reshape(-1)

            # Wiener filter if precorrect CTF mode
            if args.ctf_type == "precorrect":
                defocusU = md_columns["ctfDefocusU"][labels_ctf]
                defocusV = md_columns["ctfDefocusV"][labels_ctf]
                defocusAngle = md_columns["ctfDefocusAngle"][labels_ctf]
                cs = md_columns["ctfSphericalAberration"][labels_ctf]
                kv = md_columns["ctfVoltage"][labels_ctf][0]
                ctf = computeCTF(defocusU, defocusV, defocusAngle, cs, kv,
                                 args.sr, [2 * zernike3deep.xsize, int(2 * 0.5 * zernike3deep.xsize + 1)],
                                 labels_ctf.shape[0], True)
                ctf = ctf.reshape(x.shape[:-3] + ctf.shape[1:])
                x = wiener2DFilter(jnp.squeeze(x), ctf)[..., None]

            latents_batch, (rotations_rigid, shifts_rigid) = predict_fn(x, mask=mask)
            latents_batch, rotations_rigid, shifts_rigid = jax.tree.map(lambda a: jnp.repeat(a, n_tilts, axis=0)[labels >= 0], (latents_batch, rotations_rigid, shifts_rigid))
            labels = labels[labels >= 0]  # drop the padded tilts of tomo stacks

            # Precompute batch aligments
            rotations_batch = md_columns["euler_angles"][labels]

            # Precompute batch shifts
            shifts_batch = md_columns["shifts"][labels]

            # Get rotation matrices
            if rotations_batch.ndim == 2:
                rotations_batch = euler_matrix_batch(rotations_batch[:, 0], rotations_batch[:, 1],
                                                     rotations_batch[:, 2])

            # Consider refinement and rigid registration alignments
            rotations_refined = jnp.matmul(rotations_batch, rotations_rigid)
            shifts_refined = shifts_batch + shifts_rigid

            # Convert rotation to Euler angles in Xmipp format
            euler_angles_refined = xmippEulerFromMatrix(rotations_refined)

            # Convert to Numpy
            euler_angles_refined, shifts_refined = np.array(euler_angles_refined), np.array(shifts_refined)

            # Save to metadata
            md_pred[labels, 'angleRot'] = euler_angles_refined[..., 0]
            md_pred[labels, 'angleTilt'] = euler_angles_refined[..., 1]
            md_pred[labels, 'anglePsi'] = euler_angles_refined[..., 2]
            md_pred[labels, 'shiftX'] = shifts_refined[..., 0]
            md_pred[labels, 'shiftY'] = shifts_refined[..., 1]
            md_pred[labels, 'latent_space'] = np.asarray([",".join(np.char.mod('%f', item)) for item in latents_batch])

        # Save latents in metadata
        md_pred.write(os.path.join(args.output_path, "predicted_latents" +  os.path.splitext(args.md)[1]),
                      updateImagePaths=True)

    # If exists, clean MMAP
    # if not args.load_images_to_ram and os.path.isdir(os.path.join(mmap_output_dir, "images_mmap_grain")):
    #     shutil.rmtree(os.path.join(mmap_output_dir, "images_mmap_grain"))
