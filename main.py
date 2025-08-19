from fastapi import FastAPI
from api import routes_bias, routes_mitigation, routes_explain, routes_viz

app = FastAPI(title="AIF360 Hiring Fairness API")

app.include_router(routes_bias.router, prefix="/api")
app.include_router(routes_mitigation.router, prefix="/api")
app.include_router(routes_explain.router, prefix="/api")
app.include_router(routes_viz.router, prefix="/api")