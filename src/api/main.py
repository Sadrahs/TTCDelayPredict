"""TTC delay prediction API.

  POST /predict   delay probability and typical delay length for a route and hour
  GET  /routes    routes that can be predicted, with their latest 28-day delay rate
  GET  /hotspots  stations, routes, and causes with the most recorded delays
  GET  /stations  every subway station with its lines, coordinates, and recorded delays
  GET  /health    readiness check

Needs the trained models (python -m src.models.train) and the lookups
(python -m src.api.lookups) in src/models/saved/, or in the folder named by TTC_MODEL_DIR.

Run from the repository root:  uvicorn src.api.main:app --reload
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from src.api.lookups import TOP_N
from src.api.predictor import MissingLookup, Predictor, UnknownRoute
from src.api.schemas import (HotspotsResponse, PredictRequest, PredictResponse, RoutesResponse,
                             StationsResponse)
from src.models.train import SAVED


def create_app(model_dir=None):
    folder = Path(model_dir or os.environ.get("TTC_MODEL_DIR") or SAVED)

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = Predictor.load(folder)
        yield

    app = FastAPI(title="TTC Delay Predictor", version="0.1.0", lifespan=lifespan,
                  description="Delay risk for TTC bus, streetcar, and subway routes, trained on "
                              "2022-2024 Toronto Open Data delay logs and Pearson weather.")
    # The React front-end runs on another origin; set CORS_ORIGINS to restrict it in production.
    app.add_middleware(CORSMiddleware, allow_methods=["GET", "POST"], allow_headers=["*"],
                       allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","))

    def predictor(request: Request) -> Predictor:
        return request.app.state.predictor

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "base_rates_as_of": predictor(request).rates["as_of"]}

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request):
        try:
            return predictor(request).predict(body)
        except UnknownRoute as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    @app.get("/routes", response_model=RoutesResponse)
    def routes(request: Request, mode: Literal["bus", "streetcar", "subway"] | None = None):
        model = predictor(request)
        listed = [r for r in model.routes() if mode is None or r["mode"] == mode]
        return {"as_of": model.rates["as_of"], "routes": listed}

    @app.get("/hotspots", response_model=HotspotsResponse)
    def hotspots(request: Request,
                 mode: Literal["all", "bus", "streetcar", "subway"] = "all",
                 limit: int = Query(10, ge=1, le=TOP_N)):
        return predictor(request).hotspots(mode, limit)

    @app.get("/stations", response_model=StationsResponse)
    def stations(request: Request,
                 mode: Literal["all", "bus", "streetcar", "subway"] = "all"):
        try:
            return predictor(request).stations(mode)
        except MissingLookup as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    return app


app = create_app()
