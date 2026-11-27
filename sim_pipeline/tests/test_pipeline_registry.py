"""Tests for the decorator-based pipeline stage registry."""

from modules.pipeline_registry import (
    ensure_stages_registered,
    graph_from_registry,
)

EXPECTED_NODES = {
    "calculate_received_astro_fluxes",
    "arrange_onsky_scene",
    "define_dispersion_on_detectors",
    "generate_instrument_transmission",
    "pass_through_transmission_screens",
    "pass_through_aperture",
    "pass_from_aperture_to_detector",
    "disperse_astro_signals",
    "expose_plus_detector_effects",
    "write_detector_readouts",
    "extract_spectra_from_readouts",
    "assemble_binned_photoelectron_cubes",
    "assemble_extracted_spectra_cubes",
    "record_info_at_angle_and_qe",
}

EXPECTED_EDGES = {
    ("calculate_received_astro_fluxes", "arrange_onsky_scene"),
    ("arrange_onsky_scene", "pass_through_transmission_screens"),
    ("generate_instrument_transmission", "pass_through_transmission_screens"),
    ("pass_through_transmission_screens", "pass_through_aperture"),
    ("pass_through_aperture", "pass_from_aperture_to_detector"),
    ("pass_from_aperture_to_detector", "disperse_astro_signals"),
    ("define_dispersion_on_detectors", "disperse_astro_signals"),
    ("disperse_astro_signals", "expose_plus_detector_effects"),
    ("expose_plus_detector_effects", "write_detector_readouts"),
    ("write_detector_readouts", "extract_spectra_from_readouts"),
    ("extract_spectra_from_readouts", "record_info_at_angle_and_qe"),
    ("record_info_at_angle_and_qe", "assemble_binned_photoelectron_cubes"),
    ("record_info_at_angle_and_qe", "assemble_extracted_spectra_cubes"),
}


def test_registry_includes_expected_stages():
    registry = ensure_stages_registered()
    assert set(registry) == EXPECTED_NODES
    assert registry["expose_plus_detector_effects"].planned is False
    assert registry["define_dispersion_on_detectors"].depends_on == ()


def test_graph_edges_match_pipeline_dag():
    nodes, edges, clusters, planned, stages = graph_from_registry()
    assert set(nodes) == EXPECTED_NODES
    assert set(edges) == EXPECTED_EDGES
    assert planned == frozenset()
    assert stages == list(nodes.values())
    assert "astrophysics" in {c["label"] for c in clusters.values()}
