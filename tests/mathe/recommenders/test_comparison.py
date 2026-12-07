from pytest import approx

from dataset_recsys.mathe_recommenders import question_embedding
from dataset_recsys.utils.mathe_recsys_compare_cli import TABLE_COLUMNS, _table_rows
from dataset_recsys.utils.mathe_recsys_comparison import (
    compare_question_recommenders,
)

from tests.helpers.fakes import FakeQdrantStorageClient, fake_mathe_client


def test_compare_question_recommenders_includes_question_embedding_scores(
    monkeypatch,
):
    mathe_client = fake_mathe_client()
    mathe_client.get_question_metadata = lambda question_id: {
        "question_id": question_id,
        "topic_id": 10,
        "subtopic_id": 20,
        "topic": "Differentiation",
        "subtopic": "Derivatives",
        "keywords": ["derivatives"],
    }
    mathe_client.get_document_seed_candidates = lambda question_id: []
    mathe_client.get_document_material_metadata_by_ids = lambda material_ids: [
        {
            "material_id": 220,
            "topic_ids": [10],
            "subtopic_ids": [20],
            "keywords": ["derivatives"],
        }
    ]
    mathe_client.get_document_materials_for_question_topic_subtopic = lambda question_id: [
        {
            "material_id": 220,
            "topic_ids": [10],
            "subtopic_ids": [20],
            "keywords": ["derivatives"],
        }
    ]
    mathe_client.get_popular_document_for_question = lambda question_id: None
    mathe_client.get_document_material_details_by_ids = lambda material_ids: [
        {
            "material_id": 220,
            "title": "Partial Derivatives",
        }
    ]
    monkeypatch.setattr(
        question_embedding,
        "encode_texts",
        lambda texts, model_name: [[0.1, 0.2, 0.3]],
    )

    report = compare_question_recommenders(
        question_id=42,
        k=1,
        mathe_mirror_client=mathe_client,
        qdrant_client=FakeQdrantStorageClient(
            recommendations={},
            similar_results=[("220", 0.91)],
        ),
        question_text="differentiate x^2",
    )

    recommendation = report["strategies"]["question_embedding"]["recommendations"][0]
    assert recommendation["material_id"] == 220
    assert recommendation["scores"] == {
        "metadata_score": 1.0,
        "question_to_material_similarity": 0.91,
        "total_score": approx(0.955),
    }

    hybrid_recommendation = report["strategies"]["hybrid"]["recommendations"][0]
    assert hybrid_recommendation["material_id"] == 220
    assert hybrid_recommendation["scores"] == {
        "metadata_score": 1.0,
        "material_to_material_similarity": 0.0,
        "question_to_material_similarity": 0.91,
        "total_score": approx(0.7365),
    }

    curricular_recommendation = report["strategies"]["curricular_pool"][
        "recommendations"
    ][0]
    assert curricular_recommendation["material_id"] == 220
    assert curricular_recommendation["scores"] == {
        "keyword_jaccard": 1.0,
        "question_to_material_similarity": 0.91,
        "total_score": approx(0.964),
    }


def test_metadata_ocr_scores_do_not_include_question_similarity():
    mathe_client = fake_mathe_client()
    mathe_client.get_question_metadata = lambda question_id: {
        "question_id": question_id,
        "topic_id": 10,
        "subtopic_id": 20,
        "topic": "Differentiation",
        "subtopic": "Derivatives",
        "keywords": ["derivatives"],
    }
    mathe_client.get_document_seed_candidates = lambda question_id: [
        {
            "material_id": 220,
            "topic_ids": [10],
            "subtopic_ids": [20],
            "keywords": ["derivatives"],
        }
    ]
    mathe_client.get_document_material_metadata_by_ids = lambda material_ids: [
        {
            "material_id": 221,
            "topic_ids": [10],
            "subtopic_ids": [20],
            "keywords": [],
        }
    ]
    mathe_client.get_document_material_details_by_ids = lambda material_ids: [
        {
            "material_id": 220,
            "title": "Derivative Seed",
        },
        {
            "material_id": 221,
            "title": "Derivative Neighbor",
        },
    ]

    report = compare_question_recommenders(
        question_id=42,
        k=2,
        mathe_mirror_client=mathe_client,
        qdrant_client=FakeQdrantStorageClient(
            recommendations={"220": [("221", 0.8)]}
        ),
        strategies=["metadata"],
    )

    metadata_scores = [
        recommendation["scores"]
        for recommendation in report["strategies"]["metadata"]["recommendations"]
    ]
    assert metadata_scores
    assert all(
        set(scores) <= {
            "metadata_score",
            "material_to_material_similarity",
            "total_score",
        }
        for scores in metadata_scores
    )


def test_compare_question_recommenders_runs_selected_strategies_only(monkeypatch):
    mathe_client = fake_mathe_client()
    mathe_client.get_question_metadata = lambda question_id: {
        "question_id": question_id,
        "topic_id": 10,
        "subtopic_id": 20,
        "topic": "Differentiation",
        "subtopic": "Derivatives",
        "keywords": [],
    }
    mathe_client.get_document_materials_for_question_topic_subtopic = lambda question_id: [
        {
            "material_id": 220,
            "topic_ids": [10],
            "subtopic_ids": [20],
            "keywords": [],
        }
    ]
    mathe_client.get_document_material_details_by_ids = lambda material_ids: [
        {
            "material_id": 220,
            "title": "Derivatives",
        }
    ]
    monkeypatch.setattr(
        question_embedding,
        "encode_texts",
        lambda texts, model_name: [[0.1, 0.2, 0.3]],
    )

    report = compare_question_recommenders(
        question_id=42,
        k=1,
        mathe_mirror_client=mathe_client,
        qdrant_client=FakeQdrantStorageClient(
            recommendations={},
            similar_results=[("220", 0.91)],
        ),
        question_text="differentiate x^2",
        strategies=["curricular_pool"],
    )

    assert list(report["strategies"]) == ["curricular_pool"]


def test_comparison_csv_rows_keep_only_beatriz_columns():
    rows = _table_rows(
        [
            {
                "input": {
                    "question_id": 42,
                    "question_text": "Differentiate x^2.",
                    "topic": "Differentiation",
                    "subtopic": "Derivatives",
                },
                "comparison": {
                    "strategies": {
                        "curricular_pool": {
                            "recommendations": [
                                {
                                    "rank": 1,
                                    "material_id": 220,
                                    "title": "Derivatives",
                                    "topics": ["Differentiation"],
                                    "subtopics": ["Derivatives"],
                                    "scores": {
                                        "keyword_jaccard": 1.0,
                                        "question_to_material_similarity": 0.91,
                                        "total_score": 0.964,
                                    },
                                }
                            ]
                        }
                    }
                },
            }
        ]
    )

    assert TABLE_COLUMNS == [
        "question_id",
        "question_text",
        "question_topic",
        "question_subtopic",
        "material_id",
        "material_title",
        "material_topic",
        "material_subtopic",
        "rank",
    ]
    assert list(rows[0]) == TABLE_COLUMNS