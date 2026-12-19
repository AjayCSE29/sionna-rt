#!/usr/bin/env python3
"""Minimal reproducer for NVlabs/sionna-rt issue #81."""

import argparse
from types import SimpleNamespace

import drjit as dr
import mitsuba as mi


def make_paths(num_paths, Paths, PathsBuffer):
    total_paths = num_paths + 1
    depth_size = 2

    buffer = PathsBuffer(total_paths, depth_size, diffraction=False)

    # One path belongs to transmitter 0.
    # num_paths paths belong to transmitter 1.
    source_indices = mi.UInt([0] + [1] * num_paths)
    path_indices = mi.UInt([0] + list(range(num_paths)))

    buffer._src_indices = source_indices
    buffer._tgt_indices = dr.zeros(mi.UInt, total_paths)

    buffer._k_tx_x = dr.ones(mi.Float, total_paths)
    buffer._k_tx_y = dr.zeros(mi.Float, total_paths)
    buffer._k_tx_z = dr.zeros(mi.Float, total_paths)

    buffer._k_rx_x = dr.ones(mi.Float, total_paths)
    buffer._k_rx_y = dr.zeros(mi.Float, total_paths)
    buffer._k_rx_z = dr.zeros(mi.Float, total_paths)

    # Nonzero coefficients and delays.
    buffer.a = [[dr.ones(mi.Complex2f, total_paths)]]
    buffer.tau = (
        dr.arange(mi.Float, total_paths) * 1e-9 + 1e-9
    )
    buffer.doppler = dr.zeros(mi.Float, total_paths)

    # Populate both interaction depths with non-default values.
    active = dr.full(mi.Bool, True, total_paths)

    from sionna.rt.constants import InteractionType

    for depth_value in (1, 2):
        depth = dr.full(mi.UInt, depth_value, total_paths)

        buffer.set_interaction_type(
            depth,
            dr.full(mi.UInt, InteractionType.SENSING, total_paths),
            active,
        )

        buffer.set_shape(
            depth,
            dr.arange(mi.UInt, total_paths) + depth_value,
            active,
        )

        buffer.set_primitive(
            depth,
            dr.arange(mi.UInt, total_paths) + depth_value * 10,
            active,
        )

        buffer.set_vertex(
            depth,
            mi.Point3f(
                dr.arange(mi.Float, total_paths) + depth_value,
                dr.full(mi.Float, depth_value + 0.25, total_paths),
                dr.full(mi.Float, -depth_value, total_paths),
            ),
            active,
        )

    buffer.valid = active

    # Construct the internal Paths state without a scene simulation.
    paths = Paths.__new__(Paths)

    paths._paths_buffer = buffer
    paths._num_tx = 2
    paths._num_rx = 1

    paths._eff_tx_array_size = 1
    paths._eff_rx_array_size = 1
    paths._synthetic_array = True

    antenna_array = SimpleNamespace(
        antenna_pattern=SimpleNamespace(patterns=[None])
    )
    paths._tx_array = antenna_array
    paths._rx_array = antenna_array

    paths._tx_ind = source_indices
    paths._rx_ind = dr.zeros(mi.UInt, total_paths)
    paths._tx_ant_ind = dr.zeros(mi.UInt, total_paths)
    paths._rx_ant_ind = dr.zeros(mi.UInt, total_paths)

    paths._path_ind = path_indices
    paths._max_num_paths = num_paths

    # Two transmitters, one receiver, all stationary.
    zero = lambda n: dr.zeros(mi.Float, n)

    paths._tx_velocities = mi.Vector3f(
        zero(2), zero(2), zero(2)
    )
    paths._rx_velocities = mi.Vector3f(
        zero(1), zero(1), zero(1)
    )
    paths._wavelength = 1.0

    return paths


def materialize_inputs(paths):
    buffer = paths._paths_buffer

    dr.eval(
        paths._tx_ind,
        paths._rx_ind,
        paths._tx_ant_ind,
        paths._rx_ant_ind,
        paths._path_ind,
        paths._tx_velocities.x,
        paths._tx_velocities.y,
        paths._tx_velocities.z,
        paths._rx_velocities.x,
        paths._rx_velocities.y,
        paths._rx_velocities.z,
        buffer._src_indices,
        buffer._tgt_indices,
        buffer._k_tx_x,
        buffer._k_tx_y,
        buffer._k_tx_z,
        buffer._k_rx_x,
        buffer._k_rx_y,
        buffer._k_rx_z,
        buffer.a[0][0],
        buffer.tau,
        buffer.doppler,
        buffer._interaction_types.array,
        buffer._shapes.array,
        buffer._primitives.array,
        buffer._vertices_x.array,
        buffer._vertices_y.array,
        buffer._vertices_z.array,
    )


def profile_stage(stage, function, get_outputs):
    dr.kernel_history_clear()

    with dr.scoped_set_flag(dr.JitFlag.KernelHistory):
        function()
        dr.eval(*get_outputs())

    history = dr.kernel_history()

    hashes = {
        entry["hash"]
        for entry in history
        if entry.get("hash") is not None
    }

    misses = sum(entry.get("cache_hit") == 0 for entry in history)
    hits = sum(entry.get("cache_hit") == 1 for entry in history)

    print(f"  {stage}")
    print(f"    Recorded operations: {len(history)}")
    print(f"    Unique kernel hashes: {len(hashes)}")
    print(f"    cache_hit=0: {misses}")
    print(f"    cache_hit=1: {hits}")

    return history, hashes, misses, hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        default="llvm_ad_mono_polarized",
        help="Mitsuba variant; CUDA variant is for the L4",
    )
    parser.add_argument(
        "--counts",
        nargs="+",
        type=int,
        default=[2, 3, 5],
    )
    args = parser.parse_args()

    mi.set_variant(args.variant)

    from sionna.rt.path_solvers.paths import Paths
    from sionna.rt.path_solvers.paths_buffer import PathsBuffer

    print("Dr.Jit:", dr.__version__)
    print("Mitsuba:", mi.__version__)
    print("Variant:", args.variant)

    totals = {
        stage: {"hashes": set(), "misses": 0, "hits": 0}
        for stage in ("_build_from_buffer()", "_build_paths_components()")
    }

    for num_paths in args.counts:
        print(f"\n=== Maximum paths per pair: {num_paths} ===")
        paths = make_paths(num_paths, Paths, PathsBuffer)
        materialize_inputs(paths)

        stage_results = [
            (
                "_build_from_buffer()",
                paths._build_from_buffer,
                lambda: (
                    paths._valid.array,
                    paths._a_real.array,
                    paths._a_imag.array,
                    paths._tau.array,
                    paths._theta_t.array,
                    paths._phi_t.array,
                    paths._theta_r.array,
                    paths._phi_r.array,
                    paths._k_tx.array,
                    paths._k_rx.array,
                    paths._doppler.array,
                ),
            ),
            (
                "_build_paths_components()",
                paths._build_paths_components,
                lambda: (
                    paths._interactions.array,
                    paths._shapes.array,
                    paths._primitives.array,
                    paths._vertices.array,
                ),
            ),
        ]

        for name, function, get_outputs in stage_results:
            history, hashes, misses, hits = profile_stage(
                name, function, get_outputs
            )
            totals[name]["hashes"].update(hashes)
            totals[name]["misses"] += misses
            totals[name]["hits"] += hits

        print("  Output shapes:")
        print("    coefficients:", tuple(paths._a_real.shape))
        print("    delays:", tuple(paths._tau.shape))
        print("    interactions:", tuple(paths._interactions.shape))
        print("    vertices:", tuple(paths._vertices.shape))

    print("\n=== Aggregate across path counts ===")
    for name, values in totals.items():
        print(f"  {name}")
        print(f"    Distinct kernel hashes: {len(values['hashes'])}")
        print(f"    cache_hit=0: {values['misses']}")
        print(f"    cache_hit=1: {values['hits']}")


if __name__ == "__main__":
    main()
