"""Relabel detector samples of one code orientation as samples of another by exchanging the X and Z roles."""

import json
import sys
from pathlib import Path

import numpy as np
import stim

from src.decoding_pipeline import (
    BASES,
    ORIENTATION_INTERNAL_NAMES,
    REPOSITORY_CODE_DIRECTORY,
    read_sample_file,
)

# Each orientation on the left has the circuit of the orientation on the right with X and Z exchanged.
RELABELLING_TARGETS = {"O3": "O1", "O2": "O4"}
OTHER_TYPE = {"X": "Z", "Z": "X"}


def list_stabilizer_supports(orientation, code_distance):
    """Return the data-qubit supports of the X and Z stabilizers of one orientation, in the repository's order."""
    if str(REPOSITORY_CODE_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(REPOSITORY_CODE_DIRECTORY))
    from qec.surface_code.memory_circuit import SurfaceCode

    internal_name = ORIENTATION_INTERNAL_NAMES[orientation]
    code = SurfaceCode(
        code_distance, first_bulk_syndrome_type=internal_name[0], rotated_type=internal_name[1]
    )
    return {
        "X": [frozenset(np.flatnonzero(row).tolist()) for row in np.asarray(code.hx)],
        "Z": [frozenset(np.flatnonzero(row).tolist()) for row in np.asarray(code.hz)],
    }


def locate_detector(stabilizer_type, stabilizer_index, time_block, basis, stabilizers_per_type, syndrome_rounds):
    """Return the detector index of one stabilizer at one time block, or None when the circuit has none."""
    if time_block == 0:
        return stabilizer_index if stabilizer_type == basis else None
    if time_block == syndrome_rounds:
        if stabilizer_type != basis:
            return None
        return stabilizers_per_type + (syndrome_rounds - 1) * 2 * stabilizers_per_type + stabilizer_index
    offset = stabilizers_per_type + (time_block - 1) * 2 * stabilizers_per_type
    if stabilizer_type == "Z":
        offset += stabilizers_per_type
    return offset + stabilizer_index


def build_type_exchange_permutation(source_orientation, target_orientation, code_distance, syndrome_rounds, basis):
    """Return the target basis and the array that sends each source detector to its target detector."""
    stabilizers_per_type = (code_distance * code_distance - 1) // 2
    source_supports = list_stabilizer_supports(source_orientation, code_distance)
    target_supports = list_stabilizer_supports(target_orientation, code_distance)
    target_basis = OTHER_TYPE[basis]
    permutation = np.full(2 * syndrome_rounds * stabilizers_per_type, -1, dtype=np.int64)
    for stabilizer_type in ("X", "Z"):
        target_type = OTHER_TYPE[stabilizer_type]
        target_index_of_support = {
            support: index for index, support in enumerate(target_supports[target_type])
        }
        for stabilizer_index, support in enumerate(source_supports[stabilizer_type]):
            if support not in target_index_of_support:
                raise ValueError(
                    f"{source_orientation} is not {target_orientation} with X and Z exchanged at distance {code_distance}"
                )
            for time_block in range(syndrome_rounds + 1):
                source_detector = locate_detector(
                    stabilizer_type, stabilizer_index, time_block, basis, stabilizers_per_type, syndrome_rounds
                )
                target_detector = locate_detector(
                    target_type,
                    target_index_of_support[support],
                    time_block,
                    target_basis,
                    stabilizers_per_type,
                    syndrome_rounds,
                )
                if source_detector is not None:
                    permutation[source_detector] = target_detector
    if sorted(permutation.tolist()) != list(range(len(permutation))):
        raise ValueError("the detector relabelling is not a permutation")
    return target_basis, permutation


def build_error_table(circuit, permutation=None):
    """Return the probability of every error mechanism of a circuit, keyed by its detectors and observables."""
    table = {}
    error_model = circuit.detector_error_model(
        decompose_errors=False, approximate_disjoint_errors=True
    ).flattened()
    for instruction in error_model:
        if instruction.type != "error":
            continue
        probability = instruction.args_copy()[0]
        detectors = []
        observables = []
        for target in instruction.targets_copy():
            if target.is_relative_detector_id():
                detectors.append(int(target.val) if permutation is None else int(permutation[target.val]))
            elif target.is_logical_observable_id():
                observables.append(int(target.val))
        key = (frozenset(detectors), frozenset(observables))
        earlier = table.get(key, 0.0)
        # Two mechanisms with the same effect combine as independent events.
        table[key] = earlier * (1.0 - probability) + probability * (1.0 - earlier)
    return table


def compare_error_tables(source_table, target_table):
    """Return the mechanisms found in only one table and the largest probability difference of the shared ones."""
    shared = set(source_table) & set(target_table)
    largest_difference = max((abs(source_table[key] - target_table[key]) for key in shared), default=0.0)
    return {
        "shared_mechanisms": len(shared),
        "only_in_source": len(set(source_table) - set(target_table)),
        "only_in_target": len(set(target_table) - set(source_table)),
        "largest_probability_difference": float(largest_difference),
    }


def relabel_detectors(detectors, permutation):
    """Return the detector array with each source column moved to its target column."""
    relabelled = np.empty_like(detectors)
    relabelled[:, permutation] = detectors
    return relabelled


def write_relabelled_sample_directory(source_directory, destination_directory, source_orientation, code_distance, syndrome_rounds):
    """Write both sample files of one orientation as sample files of its relabelling target."""
    source_directory = Path(source_directory)
    destination_directory = Path(destination_directory)
    destination_directory.mkdir(parents=True, exist_ok=True)
    target_orientation = RELABELLING_TARGETS[source_orientation]
    target_basis_of = {}
    for basis in BASES:
        target_basis, permutation = build_type_exchange_permutation(
            source_orientation, target_orientation, code_distance, syndrome_rounds, basis
        )
        detectors, observables = read_sample_file(source_directory, basis)
        relabelled = relabel_detectors(detectors, permutation)
        stim.write_shot_data_file(
            data=np.concatenate([relabelled, observables], axis=1).astype(np.bool_),
            path=str(destination_directory / f"samples_{target_basis}.dets"),
            format="dets",
            num_detectors=relabelled.shape[1],
            num_observables=observables.shape[1],
        )
        with open(source_directory / f"metadata_{basis}.json", encoding="utf-8") as handle:
            metadata = json.load(handle)
        metadata["basis"] = target_basis
        metadata["code_rotation"] = ORIENTATION_INTERNAL_NAMES[target_orientation]
        with open(destination_directory / f"metadata_{target_basis}.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
        target_basis_of[basis] = target_basis
    return target_basis_of


def build_network_input(detectors, code_distance, syndrome_rounds, basis, orientation):
    """Return the input array that the repository builds for the pre-decoder from a detector array."""
    import torch

    if str(REPOSITORY_CODE_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(REPOSITORY_CODE_DIRECTORY))
    from data.predecoder_transform import dets_to_predecoder_inputs

    network_input, _, _ = dets_to_predecoder_inputs(
        torch.as_tensor(np.asarray(detectors, dtype=np.uint8)),
        distance=code_distance,
        n_rounds=syndrome_rounds,
        basis=basis,
        code_rotation=ORIENTATION_INTERNAL_NAMES[orientation],
    )
    return network_input.numpy()


def map_input_cells(first_channel, second_channel):
    """Map each occupied grid cell of one input channel to the cell of another channel that holds the same values."""
    cells = first_channel.shape[-1] * first_channel.shape[-2]
    first_series = np.ascontiguousarray(first_channel.transpose(2, 3, 0, 1).reshape(cells, -1))
    second_series = np.ascontiguousarray(second_channel.transpose(2, 3, 0, 1).reshape(cells, -1))
    cell_of_series = {
        second_series[cell].tobytes(): cell for cell in range(cells) if second_series[cell].any()
    }
    return {
        cell: cell_of_series.get(first_series[cell].tobytes())
        for cell in range(cells)
        if first_series[cell].any()
    }


def compare_native_and_relabelled_inputs(source_orientation, code_distance, basis, shots=64, seed=0):
    """Return how the network input of shots in a source orientation relates to the input of their relabelled copies."""
    target_orientation = RELABELLING_TARGETS[source_orientation]
    stabilizers_per_type = (code_distance * code_distance - 1) // 2
    # Random detector bits make the values of every grid cell distinct, so equal cells can be matched.
    generator = np.random.default_rng([seed, code_distance, BASES.index(basis)])
    detectors = generator.integers(
        0, 2, size=(shots, 2 * code_distance * stabilizers_per_type), dtype=np.uint8
    )
    target_basis, permutation = build_type_exchange_permutation(
        source_orientation, target_orientation, code_distance, code_distance, basis
    )
    native_input = build_network_input(detectors, code_distance, code_distance, basis, source_orientation)
    relabelled_input = build_network_input(
        relabel_detectors(detectors, permutation), code_distance, code_distance, target_basis, target_orientation
    )
    summary = {
        "source_orientation": source_orientation,
        "target_orientation": target_orientation,
        "code_distance": code_distance,
        "basis": basis,
        "target_basis": target_basis,
        "syndrome_cells_per_type": stabilizers_per_type,
    }
    # Channels 0 and 1 hold the X-type and Z-type syndromes; channels 2 and 3 hold their presence weights.
    for label, native_channel, relabelled_channel in (
        ("x_channel_to_z_channel", 0, 1),
        ("z_channel_to_x_channel", 1, 0),
        ("x_channel_to_x_channel", 0, 0),
        ("z_channel_to_z_channel", 1, 1),
    ):
        cell_map = map_input_cells(native_input[:, native_channel], relabelled_input[:, relabelled_channel])
        matched = {cell: other for cell, other in cell_map.items() if other is not None}
        displacements = {}
        for cell, other in matched.items():
            key = f"{other // code_distance - cell // code_distance},{other % code_distance - cell % code_distance}"
            displacements[key] = displacements.get(key, 0) + 1
        presence_agrees = all(
            np.array_equal(
                native_input[:, native_channel + 2].reshape(shots, code_distance, -1)[:, :, cell],
                relabelled_input[:, relabelled_channel + 2].reshape(shots, code_distance, -1)[:, :, other],
            )
            for cell, other in matched.items()
        )
        summary[label] = {
            "occupied_cells": len(cell_map),
            "matched_cells": len(matched),
            "row_and_column_displacements": displacements,
            "presence_weights_agree": bool(presence_agrees) if matched else None,
        }
    return summary


# The eight symmetries of the square grid of data qubits, as maps of (row, column) for a grid of side d.
GRID_SYMMETRIES = {
    "identity": lambda row, column, side: (row, column),
    "rotation by 90 degrees": lambda row, column, side: (column, side - 1 - row),
    "rotation by 180 degrees": lambda row, column, side: (side - 1 - row, side - 1 - column),
    "rotation by 270 degrees": lambda row, column, side: (side - 1 - column, row),
    "reflection of the rows": lambda row, column, side: (side - 1 - row, column),
    "reflection of the columns": lambda row, column, side: (row, side - 1 - column),
    "transposition": lambda row, column, side: (column, row),
    "anti-transposition": lambda row, column, side: (side - 1 - column, side - 1 - row),
}


def find_type_preserving_symmetries(source_orientation, target_orientation, code_distance):
    """Return the grid symmetries that send every stabilizer of the source to a stabilizer of the same type in the target."""
    source_supports = list_stabilizer_supports(source_orientation, code_distance)
    target_supports = list_stabilizer_supports(target_orientation, code_distance)
    found = []
    for name, symmetry in GRID_SYMMETRIES.items():
        qubit_map = {}
        for qubit in range(code_distance * code_distance):
            row, column = symmetry(qubit // code_distance, qubit % code_distance, code_distance)
            qubit_map[qubit] = row * code_distance + column
        if all(
            {frozenset(qubit_map[qubit] for qubit in support) for support in source_supports[stabilizer_type]}
            == set(target_supports[stabilizer_type])
            for stabilizer_type in ("X", "Z")
        ):
            found.append(name)
    return found


def build_symmetry_permutation(source_orientation, target_orientation, code_distance, syndrome_rounds, basis, symmetry_name):
    """Return the array that sends each source detector to the detector of the mapped stabilizer of the same type."""
    stabilizers_per_type = (code_distance * code_distance - 1) // 2
    symmetry = GRID_SYMMETRIES[symmetry_name]
    source_supports = list_stabilizer_supports(source_orientation, code_distance)
    target_supports = list_stabilizer_supports(target_orientation, code_distance)
    qubit_map = {}
    for qubit in range(code_distance * code_distance):
        row, column = symmetry(qubit // code_distance, qubit % code_distance, code_distance)
        qubit_map[qubit] = row * code_distance + column
    permutation = np.full(2 * syndrome_rounds * stabilizers_per_type, -1, dtype=np.int64)
    for stabilizer_type in ("X", "Z"):
        target_index_of_support = {support: index for index, support in enumerate(target_supports[stabilizer_type])}
        for stabilizer_index, support in enumerate(source_supports[stabilizer_type]):
            target_index = target_index_of_support[frozenset(qubit_map[qubit] for qubit in support)]
            for time_block in range(syndrome_rounds + 1):
                source_detector = locate_detector(
                    stabilizer_type, stabilizer_index, time_block, basis, stabilizers_per_type, syndrome_rounds
                )
                if source_detector is not None:
                    permutation[source_detector] = locate_detector(
                        stabilizer_type, target_index, time_block, basis, stabilizers_per_type, syndrome_rounds
                    )
    if sorted(permutation.tolist()) != list(range(len(permutation))):
        raise ValueError("the detector map of the symmetry is not a permutation")
    return permutation


def find_grid_transform(cell_map, code_distance):
    """Return the grid symmetry and shift that send the most matched input cells to their partners, and the count."""
    best = (None, None, 0)
    for name, symmetry in GRID_SYMMETRIES.items():
        for row_shift in (-1, 0, 1):
            for column_shift in (-1, 0, 1):
                count = 0
                for cell, other in cell_map.items():
                    row, column = symmetry(cell // code_distance, cell % code_distance, code_distance)
                    if (row + row_shift) * code_distance + column + column_shift == other and 0 <= column + column_shift < code_distance:
                        count += 1
                if count > best[2]:
                    best = (name, (row_shift, column_shift), count)
    return {"symmetry": best[0], "row_and_column_shift": best[1], "cells_that_follow_it": best[2]}


def compare_symmetric_inputs(source_orientation, target_orientation, code_distance, basis, symmetry_name, shots=64, seed=0):
    """Return how the network input of shots in a source orientation relates to the input of their mapped copies."""
    stabilizers_per_type = (code_distance * code_distance - 1) // 2
    # Random detector bits make the values of every grid cell distinct, so equal cells can be matched.
    generator = np.random.default_rng([seed, code_distance, BASES.index(basis)])
    detectors = generator.integers(0, 2, size=(shots, 2 * code_distance * stabilizers_per_type), dtype=np.uint8)
    permutation = build_symmetry_permutation(
        source_orientation, target_orientation, code_distance, code_distance, basis, symmetry_name
    )
    native_input = build_network_input(detectors, code_distance, code_distance, basis, source_orientation)
    mapped_input = build_network_input(
        relabel_detectors(detectors, permutation), code_distance, code_distance, basis, target_orientation
    )
    summary = {
        "source_orientation": source_orientation,
        "target_orientation": target_orientation,
        "code_distance": code_distance,
        "basis": basis,
        "symmetry": symmetry_name,
        "syndrome_cells_per_type": stabilizers_per_type,
    }
    # Channels 0 and 1 hold the X-type and Z-type syndromes; channels 2 and 3 hold their presence weights.
    for label, native_channel, mapped_channel in (
        ("x_channel_to_x_channel", 0, 0),
        ("z_channel_to_z_channel", 1, 1),
        ("x_channel_to_z_channel", 0, 1),
        ("z_channel_to_x_channel", 1, 0),
    ):
        cell_map = map_input_cells(native_input[:, native_channel], mapped_input[:, mapped_channel])
        matched = {cell: other for cell, other in cell_map.items() if other is not None}
        presence_agrees = all(
            np.array_equal(
                native_input[:, native_channel + 2].reshape(shots, code_distance, -1)[:, :, cell],
                mapped_input[:, mapped_channel + 2].reshape(shots, code_distance, -1)[:, :, other],
            )
            for cell, other in matched.items()
        )
        summary[label] = {
            "occupied_cells": len(cell_map),
            "matched_cells": len(matched),
            "grid_transform": find_grid_transform(matched, code_distance) if matched else None,
            "presence_weights_agree": bool(presence_agrees) if matched else None,
        }
    return summary


def map_data_qubits(symmetry_name, code_distance):
    """Return the image of every data qubit under one grid symmetry."""
    symmetry = GRID_SYMMETRIES[symmetry_name]
    images = {}
    for qubit in range(code_distance * code_distance):
        row, column = symmetry(qubit // code_distance, qubit % code_distance, code_distance)
        images[qubit] = row * code_distance + column
    return images


def find_orientation_maps(source_orientation, target_orientation, code_distance):
    """Return every pair of grid symmetry and type exchange that sends the stabilizers of the source onto those of the target."""
    source_supports = list_stabilizer_supports(source_orientation, code_distance)
    target_supports = list_stabilizer_supports(target_orientation, code_distance)
    found = []
    for symmetry_name in GRID_SYMMETRIES:
        images = map_data_qubits(symmetry_name, code_distance)
        for exchange_types in (False, True):
            if all(
                {frozenset(images[qubit] for qubit in support) for support in source_supports[stabilizer_type]}
                == set(target_supports[OTHER_TYPE[stabilizer_type] if exchange_types else stabilizer_type])
                for stabilizer_type in ("X", "Z")
            ):
                found.append((symmetry_name, exchange_types))
    return found


def build_orientation_map(source_orientation, target_orientation, code_distance, syndrome_rounds, basis, symmetry_name, exchange_types):
    """Return the target basis and the array that sends each source detector to its target detector under one map."""
    stabilizers_per_type = (code_distance * code_distance - 1) // 2
    images = map_data_qubits(symmetry_name, code_distance)
    source_supports = list_stabilizer_supports(source_orientation, code_distance)
    target_supports = list_stabilizer_supports(target_orientation, code_distance)
    target_basis = OTHER_TYPE[basis] if exchange_types else basis
    permutation = np.full(2 * syndrome_rounds * stabilizers_per_type, -1, dtype=np.int64)
    for stabilizer_type in ("X", "Z"):
        target_type = OTHER_TYPE[stabilizer_type] if exchange_types else stabilizer_type
        target_index_of_support = {support: index for index, support in enumerate(target_supports[target_type])}
        for stabilizer_index, support in enumerate(source_supports[stabilizer_type]):
            target_index = target_index_of_support[frozenset(images[qubit] for qubit in support)]
            for time_block in range(syndrome_rounds + 1):
                source_detector = locate_detector(
                    stabilizer_type, stabilizer_index, time_block, basis, stabilizers_per_type, syndrome_rounds
                )
                if source_detector is not None:
                    permutation[source_detector] = locate_detector(
                        target_type, target_index, time_block, target_basis, stabilizers_per_type, syndrome_rounds
                    )
    if sorted(permutation.tolist()) != list(range(len(permutation))):
        raise ValueError("the detector map is not a permutation")
    return target_basis, permutation


def compare_circuits_under_map(source_circuit, target_circuit, permutation):
    """Return how many error mechanisms, and what share of their probability, the mapped source circuit shares with the target."""
    source_table = build_error_table(source_circuit, permutation)
    target_table = build_error_table(target_circuit)
    source_by_detectors = {}
    target_by_detectors = {}
    for table, merged in ((source_table, source_by_detectors), (target_table, target_by_detectors)):
        for (detectors, _), probability in table.items():
            merged[detectors] = merged.get(detectors, 0.0) + probability
    shared_keys = set(source_by_detectors) & set(target_by_detectors)
    shared_probability = sum(min(source_by_detectors[key], target_by_detectors[key]) for key in shared_keys)
    return {
        "source_mechanisms": len(source_table),
        "target_mechanisms": len(target_table),
        "shared_mechanisms_with_observables": len(set(source_table) & set(target_table)),
        "shared_mechanisms_by_detectors": len(shared_keys),
        "shared_probability_share": float(shared_probability / sum(source_by_detectors.values())),
    }


def locate_boundary_stabilizers(orientation, code_distance):
    """Return, for each stabilizer type, the edges of the grid that hold its weight-two stabilizers."""
    edges = {}
    for stabilizer_type, supports in list_stabilizer_supports(orientation, code_distance).items():
        found = set()
        for support in supports:
            if len(support) != 2:
                continue
            rows = {qubit // code_distance for qubit in support}
            columns = {qubit % code_distance for qubit in support}
            if rows == {0}:
                found.add("top")
            elif rows == {code_distance - 1}:
                found.add("bottom")
            elif columns == {0}:
                found.add("left")
            elif columns == {code_distance - 1}:
                found.add("right")
        edges[stabilizer_type] = sorted(found)
    return edges


def list_logical_support(orientation, code_distance, basis):
    """Return the data qubits of the logical operator that the repository measures in one orientation and basis."""
    first_row = set(range(code_distance))
    first_column = set(range(0, code_distance * code_distance, code_distance))
    # The repository places logical X on the first row and logical Z on the first column for O1 and O4, and the reverse for O2 and O3.
    row_for_x = orientation in ("O1", "O4")
    if basis == "X":
        return first_row if row_for_x else first_column
    return first_column if row_for_x else first_row


def is_product_of_stabilizers(qubits, supports, qubit_count):
    """Return whether a set of data qubits is the support of a product of the given stabilizers, over the two-element field."""
    matrix = np.array([[1 if qubit in support else 0 for qubit in range(qubit_count)] for support in supports], dtype=np.uint8)
    target = np.array([1 if qubit in qubits else 0 for qubit in range(qubit_count)], dtype=np.uint8)

    def rank(rows):
        """Return the rank of a binary matrix."""
        rows = rows.copy()
        found = 0
        for column in range(rows.shape[1]):
            pivot = next((index for index in range(found, rows.shape[0]) if rows[index, column]), None)
            if pivot is None:
                continue
            rows[[found, pivot]] = rows[[pivot, found]]
            for index in range(rows.shape[0]):
                if index != found and rows[index, column]:
                    rows[index] ^= rows[found]
            found += 1
        return found

    return rank(matrix) == rank(np.vstack([matrix, target]))
