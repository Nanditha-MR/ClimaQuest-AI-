"""Main API v1 router aggregating all ClimaQuest AI route modules."""

from fastapi import APIRouter

from app.api.routes.anomalies import router as anomalies_router
from app.api.routes.autopsy import router as autopsy_router
from app.api.routes.explorer import router as explorer_router
from app.api.routes.hazards import router as hazards_router
from app.api.routes.health import router as health_router
from app.api.routes.integrations import router as integrations_router
from app.api.routes.intelligence_extra import router as intelligence_extra_router
from app.api.routes.locations import router as locations_router
from app.api.routes.providers import router as providers_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(providers_router)
api_router.include_router(locations_router)
api_router.include_router(explorer_router)
api_router.include_router(anomalies_router)
api_router.include_router(hazards_router)
api_router.include_router(autopsy_router)
api_router.include_router(integrations_router)
api_router.include_router(intelligence_extra_router)
