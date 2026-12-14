from backend.app.vision.detector import candidate_is_eligible_for_preview


def test_training_only_candidate_is_experimental_and_never_approved_as_validated():
    metadata = {
        "validated": False,
        "candidate_mode": "training_only",
        "validation_metrics": None,
    }

    assert candidate_is_eligible_for_preview(metadata, allow_unvalidated_candidate=True)
    assert not candidate_is_eligible_for_preview(metadata, allow_unvalidated_candidate=False)


def test_failed_validation_candidate_still_requires_explicit_experimental_mode():
    metadata = {
        "validated": False,
        "validation_metrics": {"passed": False},
    }

    assert candidate_is_eligible_for_preview(metadata, allow_unvalidated_candidate=True)
    assert not candidate_is_eligible_for_preview(metadata, allow_unvalidated_candidate=False)


def test_unvalidated_checkpoint_without_candidate_metadata_is_rejected():
    assert not candidate_is_eligible_for_preview(
        {"validated": False, "validation_metrics": None},
        allow_unvalidated_candidate=True,
    )
