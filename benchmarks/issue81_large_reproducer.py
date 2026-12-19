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



def make_multidimensional_paths(
    paths_per_pair,
    Paths,
    PathsBuffer,
    *,
    num_tx=4,
    num_rx=3,
    tx_array_size=2,
    rx_array_size=2,
    num_tx_patterns=2,
    num_rx_patterns=2,
    depth_size=4,
):
    """
    Construct a deterministic, non-synthetic multidimensional Paths fixture.

    paths_per_pair follows target-major, source-minor ordering.
    Each entry specifies the number of paths for one
    (receiver antenna, transmitter antenna) pair.
    """

    dimensions = (
        num_tx,
        num_rx,
        tx_array_size,
        rx_array_size,
        num_tx_patterns,
        num_rx_patterns,
        depth_size,
    )

    if any(value < 1 for value in dimensions):
        raise ValueError("All fixture dimensions must be positive.")

    num_src = num_tx * tx_array_size
    num_tgt = num_rx * rx_array_size
    pair_count = num_src * num_tgt

    paths_per_pair = [int(count) for count in paths_per_pair]

    if len(paths_per_pair) != pair_count:
        raise ValueError(
            f"Expected {pair_count} pair counts, "
            f"received {len(paths_per_pair)}."
        )

    if any(count < 0 for count in paths_per_pair):
        raise ValueError("Path counts cannot be negative.")

    total_paths = sum(paths_per_pair)

    if total_paths == 0:
        raise ValueError("At least one path is required.")

    source_ids = []
    target_ids = []

    for target_id in range(num_tgt):
        for source_id in range(num_src):
            count = paths_per_pair[target_id * num_src + source_id]

            source_ids.extend([source_id] * count)
            target_ids.extend([target_id] * count)

    source_indices = mi.UInt(source_ids)
    target_indices = mi.UInt(target_ids)

    # Compute the unique source-target pair index.
    src_tgt_id = target_indices * num_src + source_indices

    num_paths_per_pair = dr.zeros(mi.UInt, pair_count)

    path_indices = dr.scatter_inc(
        num_paths_per_pair,
        src_tgt_id,
    )

    dr.eval(path_indices, num_paths_per_pair)

    max_num_paths = dr.max(num_paths_per_pair)[0]

    # Allocate the path buffer.
    buffer = PathsBuffer(
        total_paths,
        depth_size,
        diffraction=False,
    )

    buffer._src_indices = source_indices
    buffer._tgt_indices = target_indices

    # One coefficient array for every RX/TX pattern combination.
    buffer.a = [
        [
            dr.ones(mi.Complex2f, total_paths)
            for _ in range(num_tx_patterns)
        ]
        for _ in range(num_rx_patterns)
    ]

    # Deterministic directions and path data.
    buffer._k_tx_x = dr.ones(mi.Float, total_paths)
    buffer._k_tx_y = dr.zeros(mi.Float, total_paths)
    buffer._k_tx_z = dr.zeros(mi.Float, total_paths)

    buffer._k_rx_x = dr.ones(mi.Float, total_paths)
    buffer._k_rx_y = dr.zeros(mi.Float, total_paths)
    buffer._k_rx_z = dr.zeros(mi.Float, total_paths)

    buffer.tau = (
        dr.arange(mi.Float, total_paths) * 1e-9 + 1e-9
    )
    buffer.doppler = dr.zeros(mi.Float, total_paths)

    active = dr.full(mi.Bool, True, total_paths)

    from sionna.rt.constants import InteractionType

    # Populate every requested interaction depth.
    for depth_value in range(1, depth_size + 1):
        depth = dr.full(
            mi.UInt,
            depth_value,
            total_paths,
        )

        buffer.set_interaction_type(
            depth,
            dr.full(
                mi.UInt,
                InteractionType.SENSING,
                total_paths,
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
                    mi.Float,
                    depth_value + 0.25,
                    total_paths,
                ),
                dr.full(
                    mi.Float,
                    -depth_value,
                    total_paths,
                ),
            ),
            active,
        )

    buffer.valid = active

    # Construct Paths without requiring a ray-tracing scene.
    paths = Paths.__new__(Paths)

    paths._paths_buffer = buffer
    paths._num_tx = num_tx
    paths._num_rx = num_rx

    paths._eff_tx_array_size = tx_array_size
    paths._eff_rx_array_size = rx_array_size
    paths._synthetic_array = False
    paths._paths_components_built = False

    tx_array = SimpleNamespace(
        array_size=tx_array_size,
        antenna_pattern=SimpleNamespace(
            patterns=[None] * num_tx_patterns
        ),
    )

    rx_array = SimpleNamespace(
        array_size=rx_array_size,
        antenna_pattern=SimpleNamespace(
            patterns=[None] * num_rx_patterns
        ),
    )

    paths._tx_array = tx_array
    paths._rx_array = rx_array

    # Derive device and antenna indices from the source/target IDs,
    # matching the real Paths constructor's antenna-first ordering.
    paths._tx_ind = source_indices // tx_array_size
    paths._rx_ind = target_indices // rx_array_size

    paths._tx_ant_ind = source_indices % tx_array_size
    paths._rx_ant_ind = target_indices % rx_array_size

    paths._path_ind = path_indices
    paths._max_num_paths = max_num_paths

    zero = lambda size: dr.zeros(mi.Float, size)

    paths._tx_velocities = mi.Vector3f(
        zero(num_tx),
        zero(num_tx),
        zero(num_tx),
    )

    paths._rx_velocities = mi.Vector3f(
        zero(num_rx),
        zero(num_rx),
        zero(num_rx),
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



def spread_counts(pair_count, active_pairs, paths_each):
    """Spread equally sized path groups across source-target pairs."""

    if not 1 <= active_pairs <= pair_count:
        raise ValueError("Invalid number of active pairs.")

    counts = [0] * pair_count

    for i in range(active_pairs):
        pair_index = i * pair_count // active_pairs
        counts[pair_index] = paths_each

    return counts


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--variant",
        default="llvm_ad_mono_polarized",
        help="Mitsuba variant; use CUDA on the L4",
    )

    parser.add_argument(
        "--experiment",
        choices=("large-stride", "large-buffer", "depth"),
        required=True,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=50,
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

    # Fixed multidimensional configuration.
    NUM_TX = 4
    NUM_RX = 3
    TX_ARRAY_SIZE = 2
    RX_ARRAY_SIZE = 2
    NUM_TX_PATTERNS = 2
    NUM_RX_PATTERNS = 2

    PAIR_COUNT = (
        NUM_TX * TX_ARRAY_SIZE
        * NUM_RX * RX_ARRAY_SIZE
    )

    # Every case has the same antenna and pattern dimensions.
    # Only the selected experiment dimension changes.
    large_stride_cases = [
        (
            "max_paths=4, total=192",
            spread_counts(PAIR_COUNT, 48, 4),
            4,
        ),
        (
            "max_paths=8, total=192",
            spread_counts(PAIR_COUNT, 24, 8),
            4,
        ),
        (
            "max_paths=16, total=192",
            spread_counts(PAIR_COUNT, 12, 16),
            4,
        ),
    ]

    large_buffer_cases = [
        (
            "total=96, max_paths=8",
            spread_counts(PAIR_COUNT, 12, 8),
            4,
        ),
        (
            "total=144, max_paths=8",
            spread_counts(PAIR_COUNT, 18, 8),
            4,
        ),
        (
            "total=192, max_paths=8",
            spread_counts(PAIR_COUNT, 24, 8),
            4,
        ),
    ]

    depth_cases = [
        (
            "depth=2, total=192, max_paths=4",
            spread_counts(PAIR_COUNT, 48, 4),
            2,
        ),
        (
            "depth=4, total=192, max_paths=4",
            spread_counts(PAIR_COUNT, 48, 4),
            4,
        ),
        (
            "depth=8, total=192, max_paths=4",
            spread_counts(PAIR_COUNT, 48, 4),
            8,
        ),
    ]

    experiments = {
        "large-stride": large_stride_cases,
        "large-buffer": large_buffer_cases,
        "depth": depth_cases,
    }

    cases = experiments[args.experiment]

    print("Dr.Jit:", dr.__version__)
    print("Mitsuba:", mi.__version__)
    print("Variant:", args.variant)
    print("Experiment:", args.experiment)
    print("Transmitter count:", NUM_TX)
    print("Receiver count:", NUM_RX)
    print("TX array size:", TX_ARRAY_SIZE)
    print("RX array size:", RX_ARRAY_SIZE)
    print("TX patterns:", NUM_TX_PATTERNS)
    print("RX patterns:", NUM_RX_PATTERNS)
    print("Source-target antenna pairs:", PAIR_COUNT)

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

    for label, paths_per_pair, depth_size in cases:
        print(f"\n{'=' * 60}")
        print(label)
        print(f"{'=' * 60}")

        paths = make_multidimensional_paths(
            paths_per_pair,
            Paths,
            PathsBuffer,
            num_tx=NUM_TX,
            num_rx=NUM_RX,
            tx_array_size=TX_ARRAY_SIZE,
            rx_array_size=RX_ARRAY_SIZE,
            num_tx_patterns=NUM_TX_PATTERNS,
            num_rx_patterns=NUM_RX_PATTERNS,
            depth_size=depth_size,
        )

        materialize_inputs(paths)

        total_paths = sum(paths_per_pair)
        active_pairs = sum(count > 0 for count in paths_per_pair)

        print("Total paths:", total_paths)
        print("Active source-target pairs:", active_pairs)
        print("Maximum paths:", int(paths._max_num_paths))
        print("Depth dimension:", depth_size)
        print("Buffer size:", paths._paths_buffer.buffer_size)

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
                name,
                function,
                get_outputs,
                args.repeats,
            )

            totals[name]["hashes"].update(hashes)
            totals[name]["misses"] += misses
            totals[name]["hits"] += hits

        print("Output shapes:")
        print("  coefficients:", tuple(paths._a_real.shape))
        print("  delays:", tuple(paths._tau.shape))
        print("  interactions:", tuple(paths._interactions.shape))
        print("  vertices:", tuple(paths._vertices.shape))

    print(f"\n{'=' * 60}")
    print("AGGREGATE:", args.experiment)
    print(f"{'=' * 60}")

    for name, values in totals.items():
        print(name)
        print("  Distinct kernel hashes:", len(values["hashes"]))
        print("  Cache misses:", values["misses"])
        print("  Cache hits:", values["hits"])


if __name__ == "__main__":
    main()
