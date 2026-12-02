"""Shop tools for the buyer agent: search, recommend and get products from the public catalog.

Thin adapters over ``store.catalog.Catalog``; the catalog holds the rules (filters,
ranking, stock). Results go back to the model as JSON with the fields a buyer sees.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from ...store.catalog import Catalog, ProductFilter, summary

Audience = Literal["men", "women", "unisex"]


class _ShopArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchProductsArgs(_ShopArgs):
    query: str = Field(default="", max_length=200, description="Keywords from the buyer, e.g. 'dress hitam'.")
    category: str | None = Field(default=None, description="bags, dresses, fragrances, jewellery, shirts, shoes, sunglasses, tops or watches.")
    audience: Audience | None = None
    max_price_idr: int | None = Field(default=None, ge=0, description="Highest price in rupiah.")
    min_rating: float | None = Field(default=None, ge=0, le=5)
    limit: int = Field(default=5, ge=1, le=10)


class RecommendProductsArgs(_ShopArgs):
    query: str = Field(default="", max_length=200, description="What the buyer wants, if anything.")
    similar_to: str | None = Field(default=None, description="product_id of a product the buyer likes; finds similar ones.")
    category: str | None = None
    audience: Audience | None = None
    max_price_idr: int | None = Field(default=None, ge=0)
    limit: int = Field(default=5, ge=1, le=10)


class GetProductArgs(_ShopArgs):
    product_id: str = Field(min_length=1, max_length=20, description="product_id, e.g. FS083.")


SHOP_DESCRIPTIONS = {
    "search_products": "Search the Kala Studio catalog by keywords and filters. Product names and descriptions are "
                       "in English: translate the buyer's keywords first (sepatu merah -> red shoes). Returns "
                       "products that match, with price in rupiah, rating and stock.",
    "recommend_products": "Recommend products for the buyer, in stock only, ranked by relevance, rating and discount. "
                          "Use similar_to with a product_id to find similar products.",
    "get_product": "Full details of one product by product_id: description, price, rating, stock.",
}


def _rows(products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [summary(p) for p in products]


def make_shop_tools(catalog: Catalog) -> list[BaseTool]:
    def search_products(query: str = "", category: str | None = None, audience: str | None = None,
                        max_price_idr: int | None = None, min_rating: float | None = None, limit: int = 5) -> str:
        filters = ProductFilter(category=category, audience=audience, max_price=max_price_idr, min_rating=min_rating)
        products = catalog.search(query, filters)[:limit]
        return json.dumps({"results": _rows(products), "total_matches": len(products)}, ensure_ascii=False)

    def recommend_products(query: str = "", similar_to: str | None = None, category: str | None = None,
                           audience: str | None = None, max_price_idr: int | None = None, limit: int = 5) -> str:
        filters = ProductFilter(category=category, audience=audience, max_price=max_price_idr, in_stock=True)
        picks = catalog.recommend(query, filters, limit, similar_to)
        rows = [{**summary(p), "score": round(p.get("score", 0.0), 3), "reasons": p.get("reasons", [])} for p in picks]
        return json.dumps({"results": rows}, ensure_ascii=False)

    def get_product(product_id: str) -> str:
        product = catalog.get(product_id)
        if product is None:
            return json.dumps({"error": "not_found", "product_id": product_id}, ensure_ascii=False)
        detail = {**summary(product), "description": product.get("description", "")}
        return json.dumps({"product": detail}, ensure_ascii=False)

    specs = [
        ("search_products", search_products, SearchProductsArgs),
        ("recommend_products", recommend_products, RecommendProductsArgs),
        ("get_product", get_product, GetProductArgs),
    ]
    return [StructuredTool.from_function(fn, name=name, description=SHOP_DESCRIPTIONS[name], args_schema=schema)
            for name, fn, schema in specs]
