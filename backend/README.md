# RL-Autoscaler Backend

Self-contained FastAPI inference service for Safe Multi-Objective RL Cloud Autoscaling (pure NumPy, no PyTorch or SB3 at runtime).

## Run Locally

```bash
cd backend
uvicorn app.main:app --reload
```

## Environment Variables

- `ALLOWED_ORIGINS`: Comma-separated list of CORS origins (default: `http://localhost:3000`).

## Endpoints

- `GET /api/health`
- `GET /api/meta`
- `POST /api/simulate`
- `POST /api/replay`
