# Commands

## Setting up the environment

python3 -version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

## Setting up the Docker for the Postgres.
docker run -d \
  --name postgres \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=<your-password> \
  -e POSTGRES_DB=logistics \
  -p 5433:5432 \
  postgres:15

  ### Schema and view creation.
  --Copy and Execute Inside the Container
  docker cp data/relational/01_schema.sql postgres:/tmp/schema.sql

  --Execute the file using this code
  docker exec -it postgres psql -U postgres -d logistics -f /tmp/schema.sql

  -- Install Dbeaver and create connection to the container using these details
    Host: localhost
    Port: 5433
    Database: logistics
    Username: postgres
    Password: <your-password>

  --After connecting to the database.
    run the insert commands in the Dbeaver from this file
    data/relational/02_seed.sql

## RAG Document Ingestion:


# Services
## MCP RAG SERVICE







