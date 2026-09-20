# SMMC Media Intelligence System — Live API + Vector Narrative Mapping

This build is designed around the supplied Elasticsearch-style social-media response and is intentionally evidence-first.

## What this build does

### 1. Dynamic API acquisition
The application can POST directly to the configured Elasticsearch/API endpoint using the same structure as the supplied script:

```python
payload = {
    "size": 20,
    "query": {
        "match": {"content": "বাংলাদেশ"}
    }
}
```

In the UI, the content query is optional. Leaving it blank requests `match_all`, subject to what the upstream endpoint permits. API credentials can be supplied in the sidebar or through environment variables:

- `SMMC_API_URL`
- `SMMC_API_USERNAME`
- `SMMC_API_PASSWORD`

The live response is saved as `data_api_response.json` when fetched through the UI so the last acquisition remains reproducible.

### 2. Vector-based post mapping
The application maps post bodies with:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

when the model is available. The model maps text into a 384-dimensional vector space and is documented as a multilingual sentence-embedding model suitable for semantic similarity, clustering and semantic search. It supports 50 languages. This is used only as a similarity aid; it is not a misinformation or truth classifier.

### 3. Multi-signal similarity groups
Two posts are not linked because they merely share a generic word such as `বাংলাদেশ`.

An edge requires:

- a semantic-vector similarity gate; and
- at least one corroborating signal such as lexical/phrase overlap, distinctive terms, same media URL, same exact URL or exact normalized text.

Temporal proximity is only supporting evidence and cannot create an edge by itself.

Accepted edges form an evidence graph. Connected components become `SIM-###` similarity groups. Each group exposes the member posts and pair-level evidence.

### 4. Claim / narrative lineage
For a searched claim or phrase, the application shows:

- earliest created record available
- first received/observed record
- timeline of matching posts
- similarity evidence
- platform and author counts
- source-reported engagement snapshot

The application never labels earliest available evidence as the original author. Origin remains `NOT ESTABLISHED` unless external provenance evidence is added.

### 5. Traction and popularity
The application distinguishes two concepts:

- **Propagation traction:** post volume acceleration over time.
- **Engagement snapshot:** source-reported reactions/shares/comments/views at the time represented by the record.

Historical engagement growth cannot be reconstructed unless the same post is captured repeatedly with changing engagement counts. The application therefore does not invent an engagement-growth curve.

### 6. Public-safety impact indicator
The system provides a group-level analyst-assist indicator, not a person-level threat score.

The indicator combines observable dimensions:

- propagation volume
- platform breadth
- volume acceleration
- current engagement snapshot
- optional multilingual NLI content indicators

The optional content model uses:
`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`

Its labels are limited to named content-risk dimensions such as imminent violence, public-safety/critical-infrastructure threats, communal hostility and unlawful public disruption, with peaceful civic advocacy/journalism represented as an explicit category.

This is a model-assisted triage signal and requires human review. It does not score people, accounts or political viewpoints.

## Important evidence boundaries

- `created_at` is the source-provided post creation time.
- `received_at` is the source/system observation time available in the record.
- Earliest created does not prove origin.
- `followers_count` is not reach.
- `total_engagement` is a source-reported snapshot, not impressions.
- An Elasticsearch total of `gte 10000` does not mean the local file contains 10000 records.
- Media URLs and dimensions do not mean the media file was downloaded or fingerprinted.
- Similarity does not establish common authorship, coordination, deception, misinformation or intent.
- All candidate findings are reviewable and auditable.

## Run

Windows:

```bat
run.bat
```

Linux/macOS:

```bash
chmod +x run.sh
./run.sh
```

Or directly:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model downloads

The first use of vector similarity may download the sentence-transformer model. The first use of the optional impact content model may download its NLI model. Keep those model downloads on a controlled network where required by organizational policy.

## Current dataset scope

The checked source response is an Elasticsearch-style API response. It contains returned hits plus Elasticsearch metadata describing the total matching result set. The app deliberately reports these as separate figures.
