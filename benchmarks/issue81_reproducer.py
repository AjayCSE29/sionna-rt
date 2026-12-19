#!/usr/bin/env python3
"""Minimal reproducer for NVlabs/sionna-rt issue #81."""

import argparse
from types import SimpleNamespace

import drjit as dr
import mitsuba as mi



def make_paths(paths_per_tx, Paths, PathsBuffer):
    """
    Build a deterministic Paths fixture.

    paths_per_tx specifies the number of paths assigned to each
    transmitter. A zero means that transmitter has no paths.
    """
    paths_per_tx = list(paths_per_tx)

    total_paths = sum(paths_per_tx)
    num_tx = len(paths_per_tx)
    depth_size = 2

    if total_paths == 0 or max(paths_per_tx) == 0:
        raise ValueError("At least one path is required.")

    source_ids = [
        tx
        for tx, count in enumerate(paths_per_tx)
        for _ in range(count)
    ]

    source_indices = mi.UInt(source_ids)
    target_indices = dr.zeros(mi.UInt, total_paths)

    # Reproduce the actual Paths constructor's path-index calculation.
    src_tgt_id = target_indices * num_tx + source_indices
    num_paths_per_pair = dr.zeros(mi.UInt, num_tx)

    path_indices = dr.scatter_inc(
        num_paths_per_pair, src_tgt_id
    )
    dr.eval(path_indices, num_paths_per_pair)

    # Derive the maximum from the actual Dr.Jit reduction.
    max_num_paths = dr.max(num_paths_per_pair)[0]

    buffer = PathsBuffer(
        total_paths, depth_size, diffraction=False
    )

    buffer._src_indices = source_indices
    buffer._tgt_indices = target_indices

    # Deterministic direction vectors.
    buffer._k_tx_x = dr.ones(mi.Float, total_paths)
    buffer._k_tx_y = dr.zeros(mi.Float, total_paths)
    buffer._k_tx_z = dr.zeros(mi.Float, total_paths)

    buffer._k_rx_x = dr.ones(mi.Float, total_paths)
    buffer._k_rx_y = dr.zeros(mi.Float, total_paths)
    buffer._k_rx_z = dr.zeros(mi.Float, total_paths)

    buffer.a = [[dr.ones(mi.Complex2f, total_paths)]]
    buffer.tau = (
        dr.arange(mi.Float, total_paths) * 1e-9 + 1e-9
    )
    buffer.doppler = dr.zeros(mi.Float, total_paths)

    # Populate interaction and geometry data with non-default values.
    active = dr.full(mi.Bool, True, total_paths)

    from sionna.rt.constants import InteractionType

    for depth_value in (1, 2):
        depth = dr.full(
            mi.UInt, depth_value, total_paths
        )

        buffer.set_interaction_type(
            depth,
            dr.full(
                mi.UInt, InteractionType.SENSING, total_paths
            ),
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
                dr.full(
                    mi.Float, depth_value + 0.25, total_paths
                ),
                dr.full(
                    mi.Float, -depth_value, total_paths
                ),
            ),
            active,
        )

    buffer.valid = active

    # Construct Paths without a full ray-tracing scene.
    paths = Paths.__new__(Paths)

    paths._paths_buffer = buffer
    paths._num_tx = num_tx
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
    paths._rx_ind = target_indices
    paths._tx_ant_ind = dr.zeros(mi.UInt, total_paths)
    paths._rx_ant_ind = dr.zeros(mi.UInt, total_paths)

    paths._path_ind = path_indices
    paths._max_num_paths = max_num_paths

    zero = lambda n: dr.zeros(mi.Float, n)

    paths._tx_velocities = mi.Vector3f(
        zero(num_tx), zero(num_tx), zero(num_tx)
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




def profile_stage(stage, function, get_outputs, repeats=7):
    """Report first-pass compilation and warm GPU execution timings."""

    dr.kernel_history_clear()

    # First pass: captures newly required compilation and execution.
    with dr.scoped_set_flag(dr.JitFlag.KernelHistory):
        function()
        dr.eval(*get_outputs())

    first_history = dr.kernel_history()

    hashes = {
        entry["hash"]
        for entry in first_history
        if entry.get("hash") is not None
    }

    misses = sum(
        entry.get("cache_hit") == 0
        for entry in first_history
    )
    hits = sum(
        entry.get("cache_hit") == 1
        for entry in first_history
    )
    disk_hits = sum(
        entry.get("cache_disk") == 1
        for entry in first_history
    )

    def timing(history, field):
        return sum(
            float(entry.get(field) or 0.0)
            for entry in history
        )

    print(f"  {stage}")
    print(f"    Recorded operations: {len(first_history)}")
    print(f"    Unique kernel hashes: {len(hashes)}")
    print(f"    Cache misses: {misses}")
    print(f"    Cache hits: {hits}")
    print(f"    Disk cache hits: {disk_hits}")

    print("    First-pass timing (ms):")
    print(
        f"      Backend compile/link: "
        f"{timing(first_history, 'backend_time'):.6f}"
    )
    print(
        f"      Code generation: "
        f"{timing(first_history, 'codegen_time'):.6f}"
    )
    print(
        f"      Execution: "
        f"{timing(first_history, 'execution_time'):.6f}"
    )

    # Warm repetitions: kernels should now be available in memory.
    dr.kernel_history_clear()

    with dr.scoped_set_flag(dr.JitFlag.KernelHistory):
        for _ in range(repeats):
            function()
            dr.eval(*get_outputs())

    warm_history = dr.kernel_history()

    warm_execution = timing(warm_history, "execution_time")
    warm_compile = timing(warm_history, "backend_time")

    print(f"    Warm repetitions: {repeats}")
    print(
        f"      Average execution: "
        f"{warm_execution / repeats:.6f} ms"
    )
    print(
        f"      Average backend compile/link: "
        f"{warm_compile / repeats:.6f} ms"
    )
    print("    Kernel hashes:")

    for kernel_hash in sorted(hashes):
        print(f"      {kernel_hash}")

    return first_history, hashes, misses, hits


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--variant",
        default="llvm_ad_mono_polarized",
        help="Mitsuba variant; CUDA is used on the L4",
    )

    parser.add_argument(
        "--experiment",
        choices=("stride", "buffer", "both"),
        default="both",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=7,
        help="Number of warm repetitions per stage and case",
    )

    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    mi.set_variant(args.variant)

    # Compatibility with Python 3.10 on the L4.
    import typing

    if not hasattr(typing, "Self"):
        from typing_extensions import Self
        typing.Self = Self

    from sionna.rt.path_solvers.paths import Paths
    from sionna.rt.path_solvers.paths_buffer import PathsBuffer

    print("Dr.Jit:", dr.__version__)
    print("Mitsuba:", mi.__version__)
    print("Variant:", args.variant)

    # Experiment 1:
    # Fixed buffer size, changing maximum paths per pair.
    stride_cases = [
        ("max_paths=2, total=12", [2, 2, 2, 2, 2, 2]),
        ("max_paths=3, total=12", [3, 3, 3, 3, 0, 0]),
        ("max_paths=4, total=12", [4, 4, 4, 0, 0, 0]),
    ]

    # Experiment 2:
    # Fixed maximum paths per pair and fixed transmitter count,
    # changing total buffer size.
    buffer_cases = [
        ("total=10, max_paths=3", [3, 3, 2, 2]),
        ("total=11, max_paths=3", [3, 3, 3, 2]),
        ("total=12, max_paths=3", [3, 3, 3, 3]),
    ]

    experiments = {
        "stride": stride_cases,
        "buffer": buffer_cases,
    }

    selected_experiments = (
        experiments.items()
        if args.experiment == "both"
        else [(args.experiment, experiments[args.experiment])]
    )

    for experiment_name, cases in selected_experiments:
        print(f"\n{'=' * 60}")
        print(f"EXPERIMENT: {experiment_name.upper()}")
        print(f"{'=' * 60}")

        totals = {
            "_build_from_buffer()": {
                "hashes": set(),
                "misses": 0,
                "hits": 0,
            },
            "_build_paths_components()": {
                "hashes": set(),
                "misses": 0,
                "hits": 0,
            },
        }

        for label, paths_per_tx in cases:
            print(f"\n--- {label} ---")
            print("Paths per transmitter:", paths_per_tx)

            paths = make_paths(
                paths_per_tx, Paths, PathsBuffer
            )

            materialize_inputs(paths)

            print(
                "Actual maximum paths:",
                int(paths._max_num_paths),
            )

            print(
                "Buffer size:",
                paths._paths_buffer.buffer_size,
            )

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
                    name, function, get_outputs, args.repeats
                )

                totals[name]["hashes"].update(hashes)
                totals[name]["misses"] += misses
                totals[name]["hits"] += hits

            print("Output shapes:")
            print("  coefficients:", tuple(paths._a_real.shape))
            print("  delays:", tuple(paths._tau.shape))
            print("  interactions:", tuple(paths._interactions.shape))
            print("  vertices:", tuple(paths._vertices.shape))

        print("\nAggregate for", experiment_name)

        for name, values in totals.items():
            print(" ", name)
            print(
                "    Distinct kernel hashes:",
                len(values["hashes"]),
            )
            print(
                "    cache_hit=0:",
                values["misses"],
            )
            print(
                "    cache_hit=1:",
                values["hits"],
            )


if __name__ == "__main__":
    main()
