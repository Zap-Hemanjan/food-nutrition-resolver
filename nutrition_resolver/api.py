from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request

from . import __version__
from .factory import build_resolver
from .models import NutritionResult, ResolveRequest
from .resolver import NotResolved, Resolver


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "resolver", None) is None:
        app.state.resolver = build_resolver()
    yield


app = FastAPI(
    title="Food Nutrition Resolver",
    version=__version__,
    description="Nutrition for restaurant and takeout food, with source, tier and confidence on every answer.",
    lifespan=lifespan,
)


def _resolver(request: Request) -> Resolver:
    return request.app.state.resolver


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "version": __version__, "sources": _resolver(request).enabled_sources()}


def _resolve(request: Request, body: ResolveRequest) -> NutritionResult:
    try:
        return _resolver(request).resolve(body)
    except NotResolved as exc:
        raise HTTPException(status_code=404, detail={"message": str(exc), "warnings": exc.warnings}) from exc


@app.post("/v1/resolve", response_model=NutritionResult)
def resolve(request: Request, body: ResolveRequest) -> NutritionResult:
    return _resolve(request, body)


@app.get("/v1/resolve", response_model=NutritionResult)
def resolve_get(
    request: Request,
    q: str = Query(..., min_length=1, max_length=300, examples=["chicken burrito bowl"]),
    restaurant: str | None = Query(None, max_length=120),
    quantity: float = Query(1, gt=0, le=20),
) -> NutritionResult:
    return _resolve(request, ResolveRequest(query=q, restaurant=restaurant, quantity=quantity))
