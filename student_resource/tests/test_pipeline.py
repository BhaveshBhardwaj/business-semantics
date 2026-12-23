from pathlib import Path

import pytest
from src.features import FEATURE_NAMES, extract_pair_features
from src.matching import MatchingModel, compute_macro_f05
from src.pipeline import run_pipeline
from src.preprocess import clean_text, extract_numbers

MODELS = Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "models"
THRESHOLD = float((MODELS / "threshold.txt").read_text())

SOURCE_1 = [
    ("S1-1", "Corner P1lates & Y0ga Stud1o LLC", "450 7th Ave Ste 1200, New York, NY 10123", "US"),
    ("S1-2", "Harbor Light Dental Clinic", "77 Beacon Street, Boston, MA 02108", "US"),
    ("S1-3", "Balaji Electronics Pvt Ltd", "14 MG Road, Bangalore 560001", "India"),
]
SOURCE_2 = [
    ("S2-1", "Corner Pilates and Yoga Studio", "450 7th Avenue, Suite 1200, New York, NY 10123", "US"),
    ("S2-2", "Red Rock Motors", "9 Canyon Rd, Phoenix, AZ 85001", "US"),
    ("S2-3", "Balaji Electronics Private Limited", "14 MG Rd, Bangalore 560001", "India"),
]


def write_source(path, rows):
    lines = ["entity_id\tname\taddress\tcountry", *("\t".join(row) for row in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_output(path):
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    return {row.split("\t")[0]: set(filter(None, row.split("\t")[1].split(","))) for row in rows}


def test_pipeline_matches_the_same_businesses(tmp_path):
    write_source(tmp_path / "test_source1.tsv", SOURCE_1)
    write_source(tmp_path / "test_source2.tsv", SOURCE_2)
    write_source(tmp_path / "test_source3.tsv", [])
    output = tmp_path / "output"

    run_pipeline(str(tmp_path), str(output), str(MODELS / "matching_xgb.json"), THRESHOLD)

    matches = read_output(output / "matching_results.tsv")
    assert matches == {"S1-1": {"S2-1"}, "S1-2": set(), "S1-3": {"S2-3"}}
    candidates = read_output(output / "candidate_pairs.tsv")
    assert all(matches[entity] <= candidates[entity] for entity in matches)


def test_bundled_model_fits_the_first_features():
    model = MatchingModel()
    model.load(str(MODELS / "matching_xgb.json"))
    assert model.model.feature_names == FEATURE_NAMES[: model.n_features()]
    assert sum(model.feature_importances().values()) == pytest.approx(100, abs=0.5)


def test_text_is_normalised():
    assert clean_text("P1lates Stud1o") == clean_text("Pilates Studio".replace("i", "l", 1).replace("io", "lo"))
    assert clean_text("Pâtisserie de l'Étoile") == "patisserie de l etoile"
    assert extract_numbers("007 main 42") == {"7", "42"}


def test_features_have_names():
    features = extract_pair_features(("A Co", "1 Elm St"), ("A Co", "", "S2-1"), 0.5, 1)
    assert len(features) == len(FEATURE_NAMES)


def test_macro_f05():
    truth = {"a": {"x", "y"}, "b": set(), "c": {"z"}}
    assert compute_macro_f05(truth, truth) == 1.0
    assert compute_macro_f05(truth, {"a": {"x"}, "b": {"q"}}) == pytest.approx((1.25 * 0.5 / 0.75) / 3)
