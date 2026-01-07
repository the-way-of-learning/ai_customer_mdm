# UK Insurance MDM - Master Data Management Solution

A production-ready Master Data Management (MDM) solution for entity resolution across multiple UK insurance source systems. Creates a Single Customer View (SCV) by matching and merging customer records using AI-powered embeddings, Neo4j graph database, and configurable survivorship rules.

## Features

- **Multi-Source Ingestion**: Load data from Web Quote, Policy Admin, Claims, and Broker systems
- **AI-Powered Matching**: Sentence transformer embeddings for semantic similarity
- **Hybrid Matching**: Combines deterministic rules with probabilistic scoring
- **UK-Specific Handling**: Postcodes, NI numbers, phone formats, nicknames
- **Graph-Based Resolution**: Neo4j for relationship visualization and querying
- **Configurable Survivorship**: Rules for golden record creation
- **Ground Truth Validation**: Precision, recall, F1 metrics

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      MDM PIPELINE                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐    │
│  │Web Quote │   │   PAS    │   │  Claims  │   │  Broker  │    │
│  └────┬─────┘   └────┬─────┘   └────┬─────┘   └────┬─────┘    │
│       │              │              │              │           │
│       └──────────────┴──────────────┴──────────────┘           │
│                           │                                     │
│                           ▼                                     │
│                  ┌─────────────────┐                           │
│                  │  Normalisation  │                           │
│                  └────────┬────────┘                           │
│                           │                                     │
│                           ▼                                     │
│                  ┌─────────────────┐                           │
│                  │   Embeddings    │ ◄── sentence-transformers │
│                  │   (Local CPU)   │                           │
│                  └────────┬────────┘                           │
│                           │                                     │
│                           ▼                                     │
│                  ┌─────────────────┐                           │
│                  │    Blocking     │                           │
│                  └────────┬────────┘                           │
│                           │                                     │
│                           ▼                                     │
│                  ┌─────────────────┐                           │
│                  │ Hybrid Matching │                           │
│                  └────────┬────────┘                           │
│                           │                                     │
│                           ▼                                     │
│                  ┌─────────────────┐                           │
│                  │   Clustering    │                           │
│                  └────────┬────────┘                           │
│                           │                                     │
│                           ▼                                     │
│            ┌─────────────────────────────┐                     │
│            │      Golden Records         │                     │
│            │    (Survivorship Rules)     │                     │
│            └─────────────┬───────────────┘                     │
│                          │                                      │
│                          ▼                                      │
│                     ┌─────────┐                                │
│                     │  Neo4j  │                                │
│                     └─────────┘                                │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- Neo4j 5.0+ (optional, for graph storage)
- ~500MB disk space for embedding model

### Installation

```bash
# Clone the repository
git clone https://github.com/company/uk-insurance-mdm.git
cd uk-insurance-mdm

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or: .venv\Scripts\activate  # Windows

# Install dependencies
pip install -e ".[dev]"
```

### Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit configuration
vim .env
```

Key settings:
```env
# Neo4j Connection
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password

# Data Paths
DATA_DIR=./data

# Model Settings (runs locally)
EMBEDDING_MODEL=all-MiniLM-L6-v2
DEVICE=cpu  # or cuda, mps
```

### Running the Pipeline

```bash
# Check Neo4j connection
mdm check-connection

# Initialize schema
mdm init-schema

# Run full pipeline
mdm run --data-dir ./data --output results.json

# View help
mdm --help
```

## Project Structure

```
uk_insurance_mdm/
├── pyproject.toml              # Project configuration
├── .env.example                # Environment template
├── README.md                   # This file
├── config/
│   ├── settings.py            # Pydantic settings
│   └── logging_config.py      # Structured logging
├── src/uk_insurance_mdm/
│   ├── __init__.py
│   ├── main.py                # CLI entry point
│   ├── pipeline.py            # Main orchestrator
│   ├── models/
│   │   ├── source_records.py  # Input models
│   │   └── golden_record.py   # Output models
│   ├── graph/
│   │   ├── neo4j_client.py    # Neo4j connection
│   │   └── operations.py      # Graph operations
│   ├── matching/
│   │   ├── embeddings.py      # Sentence transformers
│   │   └── similarity.py      # Scoring functions
│   └── utils/
│       ├── uk_data_utils.py   # UK postcodes, phones
│       └── name_utils.py      # Nickname handling
├── tests/
│   ├── unit/
│   └── integration/
└── data/                       # Source CSV files
```

## Data Files

Place your CSV files in the `data/` directory:

| File | Description |
|------|-------------|
| `web_quote_system.csv` | Web/aggregator quotes |
| `policy_admin_system.csv` | Policy administration |
| `claims_management.csv` | Claims records |
| `broker_portal.csv` | Broker channel data |

Each file must include `Global_Entity_ID` for validation.

## Configuration Options

### Matching Thresholds

```env
MATCH_THRESHOLD=0.85      # Auto-match if score >= 0.85
REVIEW_THRESHOLD=0.70     # Manual review if 0.70 <= score < 0.85
```

### Feature Weights

```env
WEIGHT_NAME_SIMILARITY=0.25
WEIGHT_ADDRESS_SIMILARITY=0.20
WEIGHT_POSTCODE_MATCH=0.15
WEIGHT_DOB_MATCH=0.15
WEIGHT_PHONE_SIMILARITY=0.10
WEIGHT_EMAIL_SIMILARITY=0.10
WEIGHT_NI_NUMBER_MATCH=0.05
```

### Embedding Model

```env
# Options: all-MiniLM-L6-v2 (fast), all-mpnet-base-v2 (accurate)
EMBEDDING_MODEL=all-MiniLM-L6-v2
DEVICE=cpu  # cpu, cuda, mps (Apple Silicon)
```

## API Usage

```python
from uk_insurance_mdm.pipeline import MDMPipeline

# Create pipeline
pipeline = MDMPipeline.from_settings()

# Run with context manager
with pipeline:
    results = pipeline.run()

print(f"Matches found: {results['matches_found']}")
print(f"F1 Score: {results['metrics']['f1_score']:.4f}")
```

## Neo4j Graph Schema

### Nodes

```cypher
(:Person {record_id, first_name, surname, postcode, ...})
(:GoldenRecord {golden_id, legal_forename, legal_surname, ...})
(:Cluster {cluster_id, confidence, ...})
```

### Relationships

```cypher
(Person)-[:MATCHED_TO {score, decision}]->(Person)
(Person)-[:BELONGS_TO_CLUSTER]->(Cluster)
(Person)-[:RESOLVED_TO]->(GoldenRecord)
```

### Example Queries

```cypher
// Find all matches for a person
MATCH (p:Person {surname: 'Smith'})-[m:MATCHED_TO]-(other)
WHERE m.decision = 'MATCH'
RETURN p, m, other

// Get cluster with multiple source systems
MATCH (c:Cluster)<-[:BELONGS_TO_CLUSTER]-(p:Person)
WITH c, collect(DISTINCT p.source_system) AS sources
WHERE size(sources) > 1
RETURN c.cluster_id, sources

// Golden record with source lineage
MATCH (g:GoldenRecord)<-[:RESOLVED_TO]-(p:Person)
RETURN g.legal_forename, g.legal_surname, 
       collect(p.source_system) AS sources
```

## Testing

```bash
# Run unit tests
pytest tests/unit -v

# Run integration tests (requires Neo4j)
pytest tests/integration -v

# Run with coverage
pytest --cov=uk_insurance_mdm --cov-report=html
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Format code
black src tests
isort src tests

# Type checking
mypy src

# Linting
ruff check src
```

## Performance

| Records | Time | Hardware |
|---------|------|----------|
| 100K | ~5 min | 4-core CPU, 16GB RAM |
| 500K | ~25 min | 8-core CPU, 32GB RAM |
| 1M | ~60 min | GPU recommended |

## Troubleshooting

### Neo4j Connection Issues

```bash
# Test connection
mdm check-connection

# Common issues:
# - Wrong URI (use bolt:// not neo4j://)
# - Firewall blocking port 7687
# - Database not running
```

### Memory Issues

```env
# Reduce batch sizes
BATCH_SIZE=500
EMBEDDING_BATCH_SIZE=128
```

### Slow Embedding Generation

```env
# Use GPU if available
DEVICE=cuda  # NVIDIA
DEVICE=mps   # Apple Silicon
```

## License

MIT License - see LICENSE file.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Run tests: `pytest`
4. Submit a pull request

## Support

- Documentation: https://company.github.io/uk-insurance-mdm
- Issues: https://github.com/company/uk-insurance-mdm/issues
