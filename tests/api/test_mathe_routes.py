import asyncio
from threading import Event

from dataset_recsys.api.routes import mathe


def test_video_recommend_endpoint_uses_video_pool_ranker(monkeypatch, mathe_test_sources):
    calls = {}
    fake_mathe_client = object()
    fake_qdrant_client = object()

    async def fake_authorized_entity_ids(claims, token):
        calls["token"] = token
        return {ds_id: "dg_ds-browse" for ds_id in mathe_test_sources.browse_ids(videos_only=False)}

    def fake_recommend_videos_for_question(**kwargs):
        calls["recommender"] = kwargs
        return ["901", "902"]

    def fail_document_recommender(**kwargs):
        raise AssertionError("document recommender must not serve the video route")

    monkeypatch.setattr(
        mathe.security,
        "get_authorized_entity_ids",
        fake_authorized_entity_ids,
    )
    monkeypatch.setattr(mathe, "get_mathe_client", lambda: fake_mathe_client)
    monkeypatch.setattr(mathe, "get_qdrant_client", lambda: fake_qdrant_client)
    monkeypatch.setattr(
        mathe,
        "recommend_videos_for_question",
        fake_recommend_videos_for_question,
    )
    monkeypatch.setattr(
        mathe,
        "recommend_from_curricular_pool",
        fail_document_recommender,
    )

    response = asyncio.run(
        mathe.get_video_recommendations(
            request=mathe.MatheRecsRequest(
                question_id="272",
                question="Explain the chain rule.",
                n=2,
            ),
            claims={"sub": "user-1"},
            token="token-1",
        )
    )

    assert calls["token"] == "token-1"
    assert calls["recommender"] == {
        "question_id": 272,
        "question": "Explain the chain rule.",
        "k": 2,
        "mathe_mirror_client": fake_mathe_client,
        "qdrant_client": fake_qdrant_client,
    }
    assert response.question_id == "272"
    assert [recommendation.material_id for recommendation in response.recommendations] == [
        "901",
        "902",
    ]


def test_document_and_video_routes_are_separate_and_legacy_route_is_removed():
    routes_by_path = {route.path: route for route in mathe.router.routes}

    video_route = routes_by_path["/dataset-recsys/mathe/recommend/videos"]
    document_route = routes_by_path["/dataset-recsys/mathe/recommend/documents"]

    assert video_route.endpoint is mathe.get_video_recommendations
    assert document_route.endpoint is mathe.get_document_recommendations
    assert "/dataset-recsys/mathe/recommend" not in routes_by_path
    assert video_route.endpoint is not document_route.endpoint


def test_recommendation_ranking_does_not_block_event_loop(monkeypatch, mathe_test_sources):
    recommender_started = Event()
    release_recommender = Event()

    async def fake_authorized_entity_ids(claims, token):
        return {ds_id: "dg_ds-browse" for ds_id in mathe_test_sources.browse_ids(videos_only=False)}

    def blocking_recommender(**kwargs):
        recommender_started.set()
        assert release_recommender.wait(timeout=2)
        return ["901"]

    monkeypatch.setattr(
        mathe.security,
        "get_authorized_entity_ids",
        fake_authorized_entity_ids,
    )
    monkeypatch.setattr(mathe, "get_mathe_client", lambda: object())
    monkeypatch.setattr(mathe, "get_qdrant_client", lambda: object())

    async def run_request():
        task = asyncio.create_task(
            mathe._get_content_recommendations(
                request=mathe.MatheRecsRequest(
                    question_id="272",
                    question="Explain the chain rule.",
                    n=1,
                ),
                claims={"sub": "user-1"},
                token="token-1",
                content_type="video",
                recommender=blocking_recommender,
            )
        )

        for _ in range(100):
            if recommender_started.is_set():
                break
            await asyncio.sleep(0.01)

        assert recommender_started.is_set()
        release_recommender.set()
        return await task

    response = asyncio.run(run_request())

    assert [item.material_id for item in response.recommendations] == ["901"]


# "Nothing to recommend" is a valid answer, not an error: both content kinds
# reply 200 with an empty list instead of 404.
def test_recommend_endpoints_return_an_empty_list_when_nothing_is_recommended(
    monkeypatch, mathe_test_sources,
):
    async def fake_authorized_entity_ids(claims, token):
        return {ds_id: "dg_ds-browse" for ds_id in mathe_test_sources.browse_ids(videos_only=False)}

    monkeypatch.setattr(
        mathe.security,
        "get_authorized_entity_ids",
        fake_authorized_entity_ids,
    )
    monkeypatch.setattr(mathe, "get_mathe_client", lambda: object())
    monkeypatch.setattr(mathe, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(mathe, "recommend_from_curricular_pool", lambda **kwargs: [])
    monkeypatch.setattr(mathe, "recommend_videos_for_question", lambda **kwargs: [])

    for endpoint in (mathe.get_document_recommendations, mathe.get_video_recommendations):
        response = asyncio.run(
            endpoint(
                request=mathe.MatheRecsRequest(
                    question_id="272",
                    question="Explain the chain rule.",
                    n=3,
                ),
                claims={"sub": "user-1"},
                token="token-1",
            )
        )

        assert isinstance(response, mathe.MatheRecsResponse)
        assert response.question_id == "272"
        assert response.recommendations == []


def test_cached_empty_result_does_not_open_mirror_or_run_live_ranker(monkeypatch, mathe_test_sources):
    async def authorized(_claims, _token):
        return {ds_id: "dg_ds-browse" for ds_id in mathe_test_sources.browse_ids(videos_only=False)}

    def fail_live(*args, **kwargs):
        raise AssertionError("cache hit must skip live ranking")

    monkeypatch.setenv("MATHE_PRECOMPUTED_RANKINGS", "true")
    monkeypatch.setattr(mathe.security, "get_authorized_entity_ids", authorized)
    monkeypatch.setattr(mathe.syncer, "get_sync_status", lambda: {})
    monkeypatch.setattr(mathe, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(mathe, "get_precomputed_ranking", lambda *args: [])
    monkeypatch.setattr(mathe, "get_mathe_client", fail_live)
    monkeypatch.setattr(mathe, "recommend_from_curricular_pool", fail_live)

    response = asyncio.run(mathe.get_document_recommendations(
        request=mathe.MatheRecsRequest(question_id="42", question="A question", n=3),
        claims={"sub": "user-1"},
        token="token",
    ))

    assert response.recommendations == []


def test_mirror_client_follows_the_location_in_the_binding(monkeypatch, mathe_test_sources):
    from unittest.mock import MagicMock

    import pytest

    from dataset_recsys.errors import ServiceError
    from dataset_recsys.storage import mathe_mirror_client
    from dataset_recsys.workflows.mathe_catalog_binding import MatheCatalogBinding

    first = mathe_mirror_client.MirrorLocation("172.16.59.5", "30432", "ds_mathe", "public")
    moved = mathe_mirror_client.MirrorLocation("172.16.59.9", "30432", "ds_mathe", "public")
    connected_hosts = []

    def connect(**kwargs):
        connected_hosts.append(kwargs["host"])
        return MagicMock()

    def read_binding(*_):
        # As the real reader does, the stored MoMa location becomes active.
        mathe_mirror_client.set_active_mirror_location(first)
        return MatheCatalogBinding(mathe_test_sources, "test", first)

    monkeypatch.setattr(mathe_mirror_client.psycopg2, "connect", connect)
    monkeypatch.setattr(mathe, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(mathe, "mathe_client", None)

    monkeypatch.setattr(mathe, "read_mathe_catalog_sources", lambda *_: None)
    with pytest.raises(ServiceError) as unbound:
        mathe.get_mathe_client()
    assert unbound.value.status_code == 503

    monkeypatch.setattr(mathe, "read_mathe_catalog_sources", read_binding)
    client = mathe.get_mathe_client()
    assert client.location == first
    assert mathe.get_mathe_client() is client  # reused while the location holds

    mathe_mirror_client.set_active_mirror_location(moved)  # e.g. a sync found a move in MoMa
    assert mathe.get_mathe_client().location == moved
    assert connected_hosts == ["172.16.59.5", "172.16.59.9"]
