from dataclasses import asdict
from dataset_recsys.storage.qdrant_client import QdrantStorageClient
from datetime import datetime, timezone
from dataset_recsys.utils.scayle import DEFAULT_LLM as DEFAULT_ENRICHMENT_LLM, enrich_batch
import os
import requests
from dotenv import load_dotenv

# load_dotenv()

def get_access_token() -> str:
    """
    Retrieves an OAuth2 access token using the Password Grant flow.
    """
    payload = {
        "grant_type": "password",
        "client_id": os.getenv("DATAGEMS_CLIENT_ID"),
        "username": os.getenv("DATAGEMS_USER"),
        "password": os.getenv("DATAGEMS_PASSWORD"),
        "scope": os.getenv("DATAGEMS_SCOPE", "openid profile email"),
    }
    
    response = requests.post(
        os.getenv("DATAGEMS_AUTH_URL"), 
        data=payload,
        timeout=10
    )
    
    if response.status_code != 200:
        print(f"Failed to retrieve token: {response.status_code} - {response.text}")
        response.raise_for_status()
        
    return response.json()["access_token"]

async def process_incremental_update(
    dataset_profile,
    application: str,
    enrichment_llm: str = DEFAULT_ENRICHMENT_LLM,
    prompt_version: str = "catalog_summary_v1",
    embedding_model: str = "allenai/specter2_base",
    qdrant_client: QdrantStorageClient | None = None,
) -> bool:
    if qdrant_client is None:
        qdrant_client = QdrantStorageClient()

    # 1. Existence Check
    if qdrant_client.exists(dataset_profile.id):
        return False

    # 2. LLM Enrichment
    # Enrich with the same model and prompt that are recorded with the
    # embedding below.
    enriched_list = enrich_batch(
        [dataset_profile], llm=enrichment_llm, prompt_version=prompt_version
    )
    enriched_profile = enriched_list[0]

    # 3. Embedding Generation
    from dataset_recsys.embeddings import build_embedding_text, encode_texts

    text_input = build_embedding_text(enriched_profile)
    vector = encode_texts([text_input], model_name=embedding_model)[0].tolist()

    # 4. Storage in Qdrant Vector DB
    qdrant_client.upsert_single_embedding(
        application=application,
        dataset_id=dataset_profile.id,
        embedding=vector,
        embedding_input=text_input,
        dataset_profile=asdict(enriched_profile),
        metadata={
            "llm": enrichment_llm,
            "prompt": prompt_version,
            "model": embedding_model,
            "run_id": f"inc_{datetime.now(timezone.utc).strftime('%Y%m%d')}",
        },
    )

    # 5. NEW DATASET RECS (Outbound)
    # Store the full ranked neighbor list; API endpoints decide how many to
    # return, after filtering out datasets the user is not authorized to see.
    neighbors = qdrant_client.find_similar(
        application=application,
        query_vector=vector,
        top_k=None,
    )

    outbound_recs = {
        res["dataset_id"]: float(res["score"])
        for res in neighbors
        if res["dataset_id"] != enriched_profile.id
    }
    qdrant_client.update_single_entity_recs(
        application=application, 
        entity_id=enriched_profile.id, 
        recommendations=outbound_recs
    )

    # 6. NEIGHBOR UPDATES (Inbound)
    # Inject the new dataset into each neighbor's Qdrant recommendation payload
    for neighbor_id, similarity_score in outbound_recs.items():
        qdrant_client.update_neighbor_recs(
            application=application,
            neighbor_id=neighbor_id,
            new_entity_id=enriched_profile.id,
            score=similarity_score,
            limit=None,
        )

    return True

if __name__ == "__main__":
    # Example usage for testing:
    #   python -m dataset_recsys.workflows.incremental_update <dataset id>
    import sys

    if len(sys.argv) != 2:
        sys.exit("Usage: python -m dataset_recsys.workflows.incremental_update <dataset id>")

    enrichment_llm = DEFAULT_ENRICHMENT_LLM
    prompt_version = "catalog_summary_v1"
    embedding_model = "allenai/specter2_base"
    application = "ds2ds"
    dataset_id = "<dataset_id>"  # Replace with a valid dataset ID for testing
    
    from dataset_recsys.ingestion.moma_dataset import MomaDataset
    moma = MomaDataset(get_access_token())
    moma.get_from_external(sys.argv[1])
    profile = moma.to_dataset_profile()

    qdrant_client = QdrantStorageClient(host="localhost", port=6333)
    print("Qdrant DB Connection OK:", qdrant_client.check_connection())

    import asyncio
    asyncio.run(process_incremental_update(profile, application=application, enrichment_llm=enrichment_llm, prompt_version=prompt_version, embedding_model=embedding_model, qdrant_client=qdrant_client))
