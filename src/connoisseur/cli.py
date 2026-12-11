"""Module 1 Lesson 3: Interactive CLI data manager and pipeline subcommands."""

from __future__ import annotations

import argparse
import json
import zipfile
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import requests

from connoisseur.chatbot import RecommendationChatbot
from connoisseur.embeddings import EmbeddingProtocol, watsonx_embed_texts
from connoisseur.evals import build_default_demo_workspace, run_offline_evaluation_suite
from connoisseur.extraction import (
    load_restaurant_paragraphs,
    save_structured_restaurants,
    structure_restaurant_dataset,
)
from connoisseur.llm import TextLLMProtocol, VisionLLMProtocol, WatsonxConfig, llm_model, vision_llm
from connoisseur.mcp import (
    ConnoisseurMCPClient,
    ConnoisseurMCPHost,
    ConnoisseurMCPServer,
    InMemoryMCPTransport,
)
from connoisseur.models import Restaurant
from connoisseur.multimodal import (
    augment_recipes_with_captions,
    augment_reviews_with_captions,
    save_json_records,
)
from connoisseur.orchestration import MultiAgentOrchestrator
from connoisseur.rag import MetadataFilter, MultimodalVectorIndex, format_rag_context
from connoisseur.store import RestaurantDataStore
from connoisseur.web import create_app

DATASET_URLS: dict[str, str] = {
    "restaurants": "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/1r_mM6ZPYNxcFv65QkzubA/California-Culinary-Map.txt",
    "recipes": "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/hpTjb6liKBLVHQK0UgMi5A/Recipes.json",
    "reviews": "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/fQUs9wQ6aB6ts6fmkD2V2w/Synthetic-User-Reviews.json",
    "recipe_images_zip": "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/5_Rr6ohviItzucyWk6nkrw/synthetic-recipe-images.zip",
}


class InteractiveDataManager:
    """Menu-driven command-line manager for Connoisseur restaurant and multimodal records."""

    def __init__(
        self,
        store: RestaurantDataStore,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
        llm_fn: TextLLMProtocol | None = None,
    ) -> None:
        self.store = store
        self._input = input_fn
        self._output = output_fn
        self._llm_fn = llm_fn

    def _prompt(self, text: str) -> str:
        return self._input(text).strip()

    def _format_price(self, price_range: int | None) -> str:
        return "$" * price_range if price_range else "N/A"

    def _print_menu(self) -> None:
        self._output("\n=== Connoisseur Companion Data Manager ===")
        self._output("1. List restaurants")
        self._output("2. View restaurant details and reviews")
        self._output("3. Search and filter restaurants")
        self._output("4. Add structured restaurant")
        self._output("5. Extract restaurant from unstructured text")
        self._output("6. Update restaurant")
        self._output("7. Delete restaurant")
        self._output("8. Browse multimodal recipes")
        self._output("9. Save dataset and print summary statistics")
        self._output("0. Exit")

    def _handle_list(self) -> None:
        restaurants = self.store.list_restaurants()
        if not restaurants:
            self._output("No restaurants loaded.")
            return
        for item in restaurants:
            rating = f"{item.rating:.1f}" if item.rating is not None else "N/A"
            self._output(
                f"[{item.item_id}] {item.name} | {item.location} | "
                f"{item.food_style} | {rating}/5 | {self._format_price(item.price_range)}"
            )

    def _handle_view(self) -> None:
        raw_id = self._prompt("Enter restaurant itemId: ")
        try:
            item_id = int(raw_id)
        except ValueError:
            self._output("Invalid itemId; expected an integer.")
            return

        item = self.store.get_by_id(item_id)
        if item is None:
            self._output(f"Restaurant {item_id} not found.")
            return

        self._output(json.dumps(item.to_record_dict(), indent=2, ensure_ascii=False))
        reviews = self.store.get_reviews_for_restaurant(item_id)
        self._output(f"Linked reviews ({len(reviews)}):")
        for rev in reviews:
            self._output(f"  - [{rev.review_id}] {rev.title} ({rev.rating}/5): {rev.text}")
            for idx, cap in enumerate(rev.image_captions, 1):
                self._output(f"      Image caption {idx}: {cap}")

    def _handle_search(self) -> None:
        query = self._prompt("Keyword (blank for any): ") or None
        location = self._prompt("Location filter (blank for any): ") or None
        food_style = self._prompt("Food style filter (blank for any): ") or None
        raw_rating = self._prompt("Minimum rating (blank for any): ")
        raw_price = self._prompt("Max price tier 1-5 (blank for any): ")

        try:
            min_rating = float(raw_rating) if raw_rating else None
            max_price = int(raw_price) if raw_price else None
        except ValueError:
            self._output("Invalid numeric filter; please enter valid numbers.")
            return

        matches = self.store.search(
            query=query,
            location=location,
            food_style=food_style,
            min_rating=min_rating,
            max_price_range=max_price,
        )
        self._output(f"Found {len(matches)} matching restaurant(s):")
        for item in matches:
            self._output(
                f"  [{item.item_id}] {item.name} ({item.location}) - "
                f"{item.food_style} ({self._format_price(item.price_range)})"
            )

    def _handle_add_structured(self) -> None:
        name = self._prompt("Name: ")
        location = self._prompt("Location: ")
        rest_type = self._prompt("Type (e.g., casual bistro): ")
        food_style = self._prompt("Food style: ")
        raw_rating = self._prompt("Rating 0-5 (optional): ")
        raw_price = self._prompt("Price tier 1-5 (optional): ")
        raw_sigs = self._prompt("Signature dishes (comma-separated): ")
        vibe = self._prompt("Vibe (optional): ") or None
        environment = self._prompt("Environment description: ")

        try:
            rating = float(raw_rating) if raw_rating else None
            price_range = int(raw_price) if raw_price else None
            signatures = [s.strip() for s in raw_sigs.split(",") if s.strip()]
            added = self.store.add_restaurant(
                {
                    "name": name,
                    "location": location,
                    "type": rest_type,
                    "food_style": food_style,
                    "rating": rating,
                    "price_range": price_range,
                    "signatures": signatures,
                    "vibe": vibe,
                    "environment": environment,
                    "shortcomings": [],
                }
            )
            self._output(f"Added restaurant [{added.item_id}] {added.name}.")
        except (ValueError, Exception) as exc:  # noqa: BLE001
            self._output(f"Could not add restaurant: {exc}")

    def _handle_add_unstructured(self) -> None:
        paragraph = self._prompt("Paste restaurant description paragraph: ")
        if not paragraph:
            self._output("Empty description skipped.")
            return
        try:
            added = self.store.add_from_unstructured_text(paragraph, llm_fn=self._llm_fn)
            self._output(f"Extracted and added [{added.item_id}] {added.name} ({added.location}).")
        except Exception as exc:  # noqa: BLE001
            self._output(f"Extraction failed: {exc}")

    def _handle_update(self) -> None:
        raw_id = self._prompt("Enter itemId to update: ")
        try:
            item_id = int(raw_id)
        except ValueError:
            self._output("Invalid itemId; expected an integer.")
            return

        if self.store.get_by_id(item_id) is None:
            self._output(f"Restaurant {item_id} not found.")
            return

        updates: dict[str, object] = {}
        location = self._prompt("New location (blank to keep): ")
        if location:
            updates["location"] = location
        raw_rating = self._prompt("New rating (blank to keep): ")
        if raw_rating:
            try:
                updates["rating"] = float(raw_rating)
            except ValueError:
                self._output("Invalid rating value.")
                return
        vibe = self._prompt("New vibe (blank to keep): ")
        if vibe:
            updates["vibe"] = vibe

        if not updates:
            self._output("No fields changed.")
            return

        try:
            updated = self.store.update_restaurant(item_id, updates)
            self._output(f"Updated [{updated.item_id}] {updated.name}.")
        except Exception as exc:  # noqa: BLE001
            self._output(f"Update failed: {exc}")

    def _handle_delete(self) -> None:
        raw_id = self._prompt("Enter itemId to delete: ")
        try:
            item_id = int(raw_id)
            removed = self.store.delete_restaurant(item_id)
            self._output(f"Deleted [{removed.item_id}] {removed.name}.")
        except ValueError:
            self._output("Invalid itemId; expected an integer.")
        except KeyError as exc:
            self._output(str(exc))

    def _handle_recipes(self) -> None:
        cuisine = self._prompt("Filter by cuisine (blank for all): ") or None
        recipes = self.store.list_recipes(cuisine=cuisine)
        if not recipes:
            self._output("No matching recipes loaded.")
            return
        for rec in recipes:
            caption = rec.image_description or "No caption recorded"
            self._output(f"[{rec.id}] {rec.name} ({rec.cuisine}) - {caption}")

    def _handle_save_and_stats(self) -> None:
        saved_path = self.store.save()
        stats = self.store.summary_stats()
        self._output(f"Saved restaurant data to {saved_path}.")
        self._output(json.dumps(stats, indent=2))

    def run(self) -> None:
        """Run interactive CLI loop until exit command or EOF."""
        actions: dict[str, Callable[[], None]] = {
            "1": self._handle_list,
            "2": self._handle_view,
            "3": self._handle_search,
            "4": self._handle_add_structured,
            "5": self._handle_add_unstructured,
            "6": self._handle_update,
            "7": self._handle_delete,
            "8": self._handle_recipes,
            "9": self._handle_save_and_stats,
        }
        while True:
            self._print_menu()
            try:
                choice = self._prompt("Select an option (0-9): ").lower()
            except (EOFError, KeyboardInterrupt):
                self._output("Session ended.")
                break

            if choice in {"0", "q", "quit", "exit"}:
                self._output("Goodbye.")
                break
            handler = actions.get(choice)
            if handler is None:
                self._output(f"Unknown option: {choice}. Choose 0 through 9.")
                continue
            handler()


def download_datasets(
    output_dir: str | Path,
    include_images: bool = False,
    session: requests.Session | None = None,
) -> dict[str, Path]:
    """Download official Module 1 datasets from IBM Cloud Object Storage to output_dir."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    client = session or requests
    downloaded: dict[str, Path] = {}

    file_map = {
        "restaurants": "California-Culinary-Map.txt",
        "recipes": "Recipes.json",
        "reviews": "Synthetic-User-Reviews.json",
    }
    for key, filename in file_map.items():
        resp = client.get(DATASET_URLS[key], timeout=30)
        resp.raise_for_status()
        dest = target_dir / filename
        dest.write_bytes(resp.content)
        downloaded[key] = dest

    if include_images:
        zip_path = target_dir / "synthetic-recipe-images.zip"
        resp = client.get(DATASET_URLS["recipe_images_zip"], timeout=120)
        resp.raise_for_status()
        zip_path.write_bytes(resp.content)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        downloaded["recipe_images_zip"] = zip_path

    return downloaded


def build_parser() -> argparse.ArgumentParser:
    """Construct top-level CLI parser for Module 1 workflows."""
    parser = argparse.ArgumentParser(
        prog="connoisseur",
        description="Connoisseur Companion Module 1 data extraction, captioning, and CLI manager.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    manage_p = subparsers.add_parser("manage", help="Launch interactive restaurant CLI manager")
    manage_p.add_argument("--restaurants", default="data/processed/structured_restaurant_data.json")
    manage_p.add_argument("--recipes", default="data/processed/augmented_food_recipe.json")
    manage_p.add_argument("--reviews", default="data/processed/augmented_user_review.json")
    manage_p.add_argument("--mock", action="store_true", help="Run with offline mock LLM")

    ext_p = subparsers.add_parser("extract-restaurants", help="Structure raw culinary map TXT")
    ext_p.add_argument("--input", required=True, help="Path to California-Culinary-Map.txt")
    ext_p.add_argument("--output", default="data/processed/structured_restaurant_data.json")
    ext_p.add_argument("--limit", type=int, default=None, help="Optional cap on paragraphs")
    ext_p.add_argument("--max-repair-attempts", type=int, default=3)
    ext_p.add_argument("--mock", action="store_true", help="Use deterministic offline mock LLM")

    rec_p = subparsers.add_parser("caption-recipes", help="Caption food recipe images")
    rec_p.add_argument("--recipes", required=True, help="Path to Recipes.json")
    rec_p.add_argument("--images-dir", required=True, help="Directory holding recipe images")
    rec_p.add_argument("--output", default="data/processed/augmented_food_recipe.json")
    rec_p.add_argument("--limit", type=int, default=None)
    rec_p.add_argument("--mock", action="store_true", help="Use deterministic offline vision mock")

    rev_p = subparsers.add_parser("caption-reviews", help="Caption user review image URLs")
    rev_p.add_argument("--reviews", required=True, help="Path to Synthetic-User-Reviews.json")
    rev_p.add_argument("--output", default="data/processed/augmented_user_review.json")
    rev_p.add_argument("--limit", type=int, default=None)
    rev_p.add_argument("--mock", action="store_true", help="Use deterministic offline vision mock")

    fetch_p = subparsers.add_parser("fetch-data", help="Download raw datasets into local data/raw")
    fetch_p.add_argument("--output-dir", default="data/raw")
    fetch_p.add_argument("--include-images", action="store_true")

    idx_p = subparsers.add_parser("build-index", help="Build multimodal RAG vector index")
    idx_p.add_argument("--restaurants", default="data/processed/structured_restaurant_data.json")
    idx_p.add_argument("--recipes", default="data/processed/augmented_food_recipe.json")
    idx_p.add_argument("--reviews", default="data/processed/augmented_user_review.json")
    idx_p.add_argument("--output", default="data/processed/multimodal_vector_index.json")
    idx_p.add_argument("--no-recipes", action="store_true", help="Exclude recipe documents")
    idx_p.add_argument("--mock", action="store_true", help="Use deterministic offline embeddings")

    rag_p = subparsers.add_parser(
        "rag-search",
        help="Query multimodal vector index with metadata filtering and fusion re-ranking",
    )
    rag_p.add_argument("--index", default="data/processed/multimodal_vector_index.json")
    rag_p.add_argument("--query", required=True, help="Natural-language text search query")
    rag_p.add_argument("--visual-query", default=None, help="Optional visual presentation query")
    rag_p.add_argument("--source-type", choices=["restaurant", "recipe"], default=None)
    rag_p.add_argument("--location", default=None)
    rag_p.add_argument("--style", default=None, help="Cuisine or food style substring filter")
    rag_p.add_argument("--min-rating", type=float, default=None)
    rag_p.add_argument("--max-price", type=int, default=None)
    rag_p.add_argument("--require-visual", action="store_true")
    rag_p.add_argument("--fusion", choices=["weighted", "rrf"], default="weighted")
    rag_p.add_argument("--alpha", type=float, default=0.65)
    rag_p.add_argument("--top-k", type=int, default=5)
    rag_p.add_argument("--no-rerank", action="store_true")
    rag_p.add_argument("--mock", action="store_true", help="Use deterministic offline embeddings")

    chat_p = subparsers.add_parser(
        "chat",
        help="Start multi-turn recommendation chatbot over the multimodal vector index",
    )
    chat_p.add_argument("--index", default="data/processed/multimodal_vector_index.json")
    chat_p.add_argument("--restaurants", default="data/processed/structured_restaurant_data.json")
    chat_p.add_argument("--recipes", default="data/processed/augmented_food_recipe.json")
    chat_p.add_argument("--reviews", default="data/processed/augmented_user_review.json")
    chat_p.add_argument("--message", default=None, help="Run a single chat turn non-interactively")
    chat_p.add_argument("--show-trace", action="store_true", help="Print role handoff trace")
    chat_p.add_argument("--top-k", type=int, default=3)
    chat_p.add_argument("--mock", action="store_true", help="Use deterministic offline mocks")

    mcp_srv_p = subparsers.add_parser(
        "mcp-server",
        help="Run MCP server over stdio or inspect its tool/resource manifest",
    )
    mcp_srv_p.add_argument("--index", default="data/processed/multimodal_vector_index.json")
    mcp_srv_p.add_argument(
        "--restaurants", default="data/processed/structured_restaurant_data.json"
    )
    mcp_srv_p.add_argument("--recipes", default="data/processed/augmented_food_recipe.json")
    mcp_srv_p.add_argument("--reviews", default="data/processed/augmented_user_review.json")
    mcp_srv_p.add_argument("--inspect", action="store_true", help="Print MCP capability manifest")
    mcp_srv_p.add_argument("--mock", action="store_true", help="Use deterministic offline mocks")

    mcp_ask_p = subparsers.add_parser(
        "mcp-ask",
        help="Query Connoisseur capabilities through an MCP Host and Client connection",
    )
    mcp_ask_p.add_argument("--index", default="data/processed/multimodal_vector_index.json")
    mcp_ask_p.add_argument(
        "--restaurants", default="data/processed/structured_restaurant_data.json"
    )
    mcp_ask_p.add_argument("--recipes", default="data/processed/augmented_food_recipe.json")
    mcp_ask_p.add_argument("--reviews", default="data/processed/augmented_user_review.json")
    mcp_ask_p.add_argument("--query", required=True, help="User prompt routed through MCP host")
    mcp_ask_p.add_argument("--top-k", type=int, default=3)
    mcp_ask_p.add_argument("--max-tool-calls", type=int, default=3)
    mcp_ask_p.add_argument("--show-tools", action="store_true", help="Print MCP tool call audit")
    mcp_ask_p.add_argument("--mock", action="store_true", help="Use deterministic offline mocks")

    eval_p = subparsers.add_parser(
        "eval",
        help="Run automated offline Pass 2 evaluation harness",
    )
    eval_p.add_argument("--index", default="data/processed/multimodal_vector_index.json")
    eval_p.add_argument(
        "--restaurants", default="data/processed/structured_restaurant_data.json"
    )
    eval_p.add_argument("--recipes", default="data/processed/augmented_food_recipe.json")
    eval_p.add_argument("--reviews", default="data/processed/augmented_user_review.json")
    eval_p.add_argument("--mock", action="store_true", help="Use deterministic offline mocks")

    serve_p = subparsers.add_parser(
        "serve",
        help="Start the interactive FastAPI web workspace",
    )
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--index", default="data/processed/multimodal_vector_index.json")
    serve_p.add_argument(
        "--restaurants", default="data/processed/structured_restaurant_data.json"
    )
    serve_p.add_argument("--recipes", default="data/processed/augmented_food_recipe.json")
    serve_p.add_argument("--reviews", default="data/processed/augmented_user_review.json")
    serve_p.add_argument("--mock", action="store_true", help="Use deterministic offline mocks")

    return parser


def _resolve_config(use_mock: bool) -> WatsonxConfig:
    base_cfg = WatsonxConfig.from_env()
    return WatsonxConfig(
        url=base_cfg.url,
        project_id=base_cfg.project_id,
        apikey=base_cfg.apikey,
        text_model_id=base_cfg.text_model_id,
        vision_model_id=base_cfg.vision_model_id,
        embedding_model_id=base_cfg.embedding_model_id,
        mock_mode=base_cfg.mock_mode or use_mock,
    )


def _resolve_callers(use_mock: bool) -> tuple[TextLLMProtocol, VisionLLMProtocol]:
    cfg = _resolve_config(use_mock)
    return partial(llm_model, config=cfg), partial(vision_llm, config=cfg)


def _resolve_embedder(use_mock: bool) -> EmbeddingProtocol:
    cfg = _resolve_config(use_mock)
    return partial(watsonx_embed_texts, config=cfg)


def _load_store_and_index(
    args: argparse.Namespace,
    embed_fn: EmbeddingProtocol,
) -> tuple[RestaurantDataStore, MultimodalVectorIndex]:
    store = RestaurantDataStore.load(
        restaurants_path=args.restaurants,
        recipes_path=args.recipes,
        reviews_path=args.reviews,
    )
    index_path = Path(args.index)
    if index_path.is_file():
        index = MultimodalVectorIndex.load(index_path, embed_fn=embed_fn)
    else:
        index = MultimodalVectorIndex.from_store(store=store, embed_fn=embed_fn)
    return store, index


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Connoisseur Companion Modules 1-4 workflows."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "fetch-data":
        downloaded = download_datasets(args.output_dir, include_images=args.include_images)
        for name, path in downloaded.items():
            print(f"Downloaded {name}: {path}")
        return 0

    use_mock = getattr(args, "mock", False)
    text_fn, vis_fn = _resolve_callers(use_mock)
    embed_fn = _resolve_embedder(use_mock)

    if args.command == "extract-restaurants":
        paragraphs = load_restaurant_paragraphs(args.input)
        if args.limit is not None:
            paragraphs = paragraphs[: args.limit]
        records = structure_restaurant_dataset(
            paragraphs,
            llm_fn=text_fn,
            max_repair_attempts=args.max_repair_attempts,
        )
        out_path = save_structured_restaurants(records, args.output)
        print(f"Structured {len(records)} restaurant(s) -> {out_path}")
        return 0

    if args.command == "caption-recipes":
        recipes = json.loads(Path(args.recipes).read_text(encoding="utf-8"))
        if args.limit is not None:
            recipes = recipes[: args.limit]
        enriched = augment_recipes_with_captions(recipes, args.images_dir, vision_fn=vis_fn)
        out_path = save_json_records(enriched, args.output)
        print(f"Captioned {len(enriched)} recipe(s) -> {out_path}")
        return 0

    if args.command == "caption-reviews":
        reviews = json.loads(Path(args.reviews).read_text(encoding="utf-8"))
        if args.limit is not None:
            reviews = reviews[: args.limit]
        fetcher = (
            (lambda _url: _make_placeholder_bytes())
            if getattr(args, "mock", False)
            else None
        )
        enriched = augment_reviews_with_captions(reviews, vision_fn=vis_fn, fetcher_fn=fetcher)
        out_path = save_json_records(enriched, args.output)
        print(f"Captioned {len(enriched)} review(s) -> {out_path}")
        return 0

    if args.command == "build-index":
        store = RestaurantDataStore.load(
            restaurants_path=args.restaurants,
            recipes_path=args.recipes,
            reviews_path=args.reviews,
        )
        index = MultimodalVectorIndex.from_store(
            store=store,
            embed_fn=embed_fn,
            include_recipes=not args.no_recipes,
        )
        out_path = index.save(args.output)
        stats = index.stats()
        print(f"Built multimodal vector index ({stats['total_documents']} docs) -> {out_path}")
        return 0

    if args.command == "rag-search":
        index = MultimodalVectorIndex.load(args.index, embed_fn=embed_fn)
        filters = MetadataFilter(
            source_type=args.source_type,
            location=args.location,
            cuisine_or_style=args.style,
            min_rating=args.min_rating,
            max_price_range=args.max_price,
            require_visual_evidence=args.require_visual,
        )
        hits = index.search_multimodal(
            args.query,
            visual_query=args.visual_query,
            top_k=args.top_k,
            filters=filters,
            fusion_method=args.fusion,
            alpha=args.alpha,
            rerank=not args.no_rerank,
        )
        output_payload = {
            "hits": [hit.model_dump() for hit in hits],
            "context": format_rag_context(hits),
        }
        print(json.dumps(output_payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "chat":
        _, index = _load_store_and_index(args, embed_fn)
        orchestrator = MultiAgentOrchestrator(
            index=index,
            llm_fn=text_fn,
            use_llm=not use_mock,
        )
        bot = RecommendationChatbot(orchestrator=orchestrator, top_k=args.top_k)
        if args.message is not None:
            reply = bot.handle_turn(args.message)
            print(reply)
            if args.show_trace:
                print("\n--- Trace ---")
                print(bot.handle_turn("/trace"))
        else:
            bot.run_interactive()
        return 0

    if args.command == "mcp-server":
        store, index = _load_store_and_index(args, embed_fn)
        orchestrator = MultiAgentOrchestrator(
            index=index,
            llm_fn=text_fn,
            use_llm=not use_mock,
        )
        server = ConnoisseurMCPServer(store=store, index=index, orchestrator=orchestrator)
        if args.inspect:
            print(json.dumps(server.manifest(), indent=2, ensure_ascii=False))
        else:
            server.serve_stdio()
        return 0

    if args.command == "mcp-ask":
        store, index = _load_store_and_index(args, embed_fn)
        orchestrator = MultiAgentOrchestrator(
            index=index,
            llm_fn=text_fn,
            use_llm=not use_mock,
        )
        server = ConnoisseurMCPServer(store=store, index=index, orchestrator=orchestrator)
        with ConnoisseurMCPClient(InMemoryMCPTransport(server)) as client:
            host = ConnoisseurMCPHost(
                client=client,
                llm_fn=text_fn,
                use_llm=not use_mock,
                max_tool_calls=args.max_tool_calls,
            )
            host_reply = host.ask(args.query, top_k=args.top_k)
        print(host_reply.answer)
        if args.show_tools:
            print("\n--- MCP Tool Audit ---")
            audit = {
                "discovered_tools": host_reply.discovered_tools,
                "resources_read": host_reply.resources_read,
                "tool_calls": [tc.model_dump() for tc in host_reply.tool_calls],
                "citations": host_reply.citations,
            }
            print(json.dumps(audit, indent=2, ensure_ascii=False))
        return 0

    if args.command == "eval":
        if Path(args.restaurants).is_file():
            store, index = _load_store_and_index(args, embed_fn)
        else:
            store, index = build_default_demo_workspace()
        report = run_offline_evaluation_suite(store=store, index=index)
        print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
        return 0 if report.passed_cases == report.total_cases else 1

    if args.command == "serve":
        import uvicorn

        if Path(args.restaurants).is_file():
            store, index = _load_store_and_index(args, embed_fn)
        else:
            store, index = build_default_demo_workspace()
        app = create_app(store=store, index=index, use_mock=use_mock)
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return 0

    if args.command == "manage":
        store = RestaurantDataStore.load(
            restaurants_path=args.restaurants,
            recipes_path=args.recipes,
            reviews_path=args.reviews,
        )
        InteractiveDataManager(store, llm_fn=text_fn).run()
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2


def _make_placeholder_bytes() -> bytes:
    """Create tiny in-memory PNG bytes when running caption-reviews in --mock mode."""
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(161, 0, 255)).save(buf, format="PNG")
    return buf.getvalue()


__all__ = [
    "DATASET_URLS",
    "InteractiveDataManager",
    "Restaurant",
    "build_parser",
    "download_datasets",
    "main",
]
