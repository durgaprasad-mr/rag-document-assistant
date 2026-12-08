# Railway React deployment

Use the existing backend volume mounted at /storage. Set CHROMA_PATH=/storage/chroma_db and DATA_PATH=/storage/data only after verifying existing paths. Set WORKSPACE_KEYS to a JSON mapping of distinct workspace names to distinct cryptographically random keys (at least 32 characters). Provision keys securely outside Git. This is administrator-provisioned workspace authentication, not self-service accounts. Legacy shared documents are not exposed or migrated.

Backend Dockerfile: Dockerfile; health: /health; PORT=8000.
Frontend Dockerfile: web/Dockerfile; health: /; PORT=8501; BACKEND_URL=http://backend.railway.internal:8000 (no trailing slash).
Use private networking and HTTPS for the public frontend. Do not expose the backend publicly.

Validate npm install && npm run build in web, pytest, both Docker builds, and authenticated upload/query with two distinct keys before changing production. Use synthetic PDFs only.
