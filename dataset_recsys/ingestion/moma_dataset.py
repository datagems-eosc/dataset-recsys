import requests
import structlog

from dataset_recsys.api.logging.logging_config import correlation_headers
from dataset_recsys.errors import UpstreamServiceError, dataset_not_found, response_body
from dataset_recsys.ingestion.fetch_gems_datasets import (
    DatasetProfile,
    get_dmm_base_url,
)


logger = structlog.get_logger(__name__)


def moma_search_url() -> str:
    """Dataset search endpoint of the DMM instance set by DMM_BASE_URL."""
    return get_dmm_base_url() + "/api/v1/dataset/search"

class MomaDataset:
    def __init__(self, user_token: str):
        self.external_id = None
        self.user_token = user_token

    def _moma_get(
        self, endpoint: str | None = None, params: dict | None = None
    ) -> dict:
        """Generalized GET request to MOMA with user token attached.

        Failures are raised as UpstreamServiceError so the API returns them
        in the common error format, with MoMa's own error object in ``causes``.
        """
        endpoint = endpoint or moma_search_url()
        try:
            resp = requests.get(
                endpoint,
                params=params,
                headers={"Authorization": f"Bearer {self.user_token}", **correlation_headers()},
                timeout=10,
            )
        except requests.Timeout as e:
            logger.error("MoMa request timed out", error=str(e))
            raise UpstreamServiceError.unreachable("MoMa", "MOMA_UNAVAILABLE", timeout=True) from e
        except requests.RequestException as e:
            logger.error("MoMa request failed", error=str(e))
            raise UpstreamServiceError.unreachable("MoMa", "MOMA_UNAVAILABLE") from e

        if resp.status_code >= 400:
            body = response_body(resp)
            logger.error("MoMa returned an error", status_code=resp.status_code, response=body)
            raise UpstreamServiceError.from_response("MoMa", "MOMA_ERROR", resp.status_code, body)

        try:
            return resp.json()
        except ValueError as e:
            logger.error("MoMa returned a non-JSON response", status_code=resp.status_code)
            raise UpstreamServiceError.invalid_response("MoMa", "MOMA_INVALID_RESPONSE") from e

    def get_from_external(self, id: str):
        self.external_id = id
        properties = self.get_dataset_properties(id)
        self.name = properties.get("name", "")
        self.metadata = " ".join(
            x if isinstance(x, str) else " ".join(x)
            for x in properties.values()
            if x is not None
        )

    def get_dataset_properties(self, id: str, properties=None) -> dict:
        if properties is None:
            properties = [
                "description",
                "headline",
                "keywords",
                "fieldOfScience",
                "name",
            ]

        data = self._moma_get(
            params={"nodeIds": [id], "properties": properties}
        )
        try:
            return data["datasets"][0]["nodes"][0]["properties"]
        except (KeyError, IndexError, TypeError):
            # MoMa knows no such dataset, or the caller cannot see it.
            raise dataset_not_found(id)

    def get_all_external_ids(self):
        data = self._moma_get(params={"properties": ["name"]})
        return [x["nodes"][0]["id"] for x in data["datasets"]]

    def get_dataset_graph(self, dataset_id: str) -> list[dict]:
        """Return the dataset graph's nodes, including its exact dataset root."""
        endpoint = f"{get_dmm_base_url()}/api/v1/dataset/get/{dataset_id}"
        data = self._moma_get(endpoint=endpoint)
        graph = data.get("dataset") if isinstance(data, dict) else None
        nodes = graph.get("nodes") if isinstance(graph, dict) else None
        if not isinstance(nodes, list) or not all(
            isinstance(node, dict)
            and isinstance(node.get("labels"), list)
            and isinstance(node.get("properties"), dict)
            for node in nodes
        ):
            raise UpstreamServiceError.invalid_response("MoMa", "MOMA_INVALID_RESPONSE")
        roots = [node for node in nodes if node.get("id") == dataset_id and "sc:Dataset" in node["labels"]]
        if len(roots) != 1:
            raise UpstreamServiceError.invalid_response("MoMa", "MOMA_INVALID_RESPONSE")
        return nodes

    def to_dataset_profile(self) -> DatasetProfile:
        """
        Converts the raw metadata fetched from DataGEMS/MOMA 
        into the standard DatasetProfile format used by the recsys.
        """
        # Ensure metadata is a dict
        props = self.metadata if isinstance(self.metadata, dict) else {}
        
        # Extract fields following the logic in fetch_gems_datasets.py
        title = self.name or props.get("name", "")
        headline = props.get("headline", "")
        
        # Handle keywords (ensuring it's a string)
        kw = props.get("keywords", "")
        if isinstance(kw, list):
            keywords = ", ".join(filter(None, kw))
        else:
            keywords = str(kw)

        return DatasetProfile(
            id=self.external_id,
            title=title.strip(),
            headline=headline.strip() if headline.lower() != title.lower() else "",
            description=props.get("description", "").strip(),
            keywords=keywords,
            field_of_science=str(props.get("fieldOfScience", "")),
            catalog_summary=""  # This will be filled by the LLM enrichment step
        )
