"""Command-line interface for UK Insurance MDM.

This module provides the CLI entry point for running the MDM pipeline.

Example:
    $ mdm run --data-dir ./data
    $ mdm validate --ground-truth
"""

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from uk_insurance_mdm.config.logging_config import setup_logging
from uk_insurance_mdm.config.settings import get_settings

app = typer.Typer(
    name="mdm",
    help="UK Insurance Master Data Management Pipeline",
    add_completion=False,
)

console = Console()


@app.command()
def run(
    data_dir: Optional[Path] = typer.Option(
        None,
        "--data-dir",
        "-d",
        help="Directory containing source CSV files",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output file for results (JSON)",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        "-l",
        help="Logging level",
    ),
    skip_neo4j: bool = typer.Option(
        False,
        "--skip-neo4j",
        help="Skip Neo4j storage (matching only)",
    ),
) -> None:
    """Run the MDM pipeline."""
    setup_logging(level=log_level, log_format="console")

    console.print("[bold blue]UK Insurance MDM Pipeline[/bold blue]")
    console.print()

    from uk_insurance_mdm.pipeline import MDMPipeline

    try:
        # Update settings if data_dir provided
        if data_dir:
            import os
            os.environ["DATA_DIR"] = str(data_dir)

        pipeline = MDMPipeline.from_settings()

        with pipeline:
            results = pipeline.run()

        # Display results
        console.print()
        console.print("[bold green]Pipeline Complete![/bold green]")
        console.print()

        table = Table(title="Pipeline Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")

        table.add_row("Total Records", f"{results['total_records']:,}")
        table.add_row("Total Clusters", f"{results['total_clusters']:,}")
        table.add_row("Golden Records", f"{results['golden_records']:,}")
        table.add_row("Matches Found", f"{results['matches_found']:,}")
        table.add_row("Duration", f"{results['duration_seconds']:.2f}s")

        console.print(table)

        # Metrics table
        if results.get("metrics"):
            console.print()
            metrics_table = Table(title="Validation Metrics")
            metrics_table.add_column("Metric", style="cyan")
            metrics_table.add_column("Value", style="magenta")

            metrics = results["metrics"]
            metrics_table.add_row("Precision", f"{metrics['precision']:.4f}")
            metrics_table.add_row("Recall", f"{metrics['recall']:.4f}")
            metrics_table.add_row("F1 Score", f"{metrics['f1_score']:.4f}")
            metrics_table.add_row("Cluster Purity", f"{metrics['cluster_purity']:.4f}")

            console.print(metrics_table)

        # Save results
        if output:
            with open(output, "w") as f:
                json.dump(results, f, indent=2, default=str)
            console.print(f"\nResults saved to: {output}")

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command()
def check_connection() -> None:
    """Check Neo4j connection."""
    setup_logging(level="INFO", log_format="console")

    from uk_insurance_mdm.graph import Neo4jClient

    console.print("[bold blue]Checking Neo4j Connection[/bold blue]")
    console.print()

    settings = get_settings()

    console.print(f"URI: {settings.neo4j.uri}")
    console.print(f"Database: {settings.neo4j.database}")
    console.print()

    try:
        client = Neo4jClient.from_settings()
        client.connect()

        if client.is_connected:
            console.print("[bold green]✓ Connected successfully![/bold green]")

            # Get statistics
            stats = client.get_statistics()
            if stats["nodes"]:
                console.print("\nExisting data:")
                for label, count in stats["nodes"].items():
                    console.print(f"  {label}: {count:,} nodes")
        else:
            console.print("[bold red]✗ Connection failed[/bold red]")

        client.close()

    except Exception as e:
        console.print(f"[bold red]✗ Connection error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command()
def init_schema() -> None:
    """Initialize Neo4j schema and indexes."""
    setup_logging(level="INFO", log_format="console")

    from uk_insurance_mdm.graph import GraphSchema, Neo4jClient

    console.print("[bold blue]Initializing Neo4j Schema[/bold blue]")

    try:
        client = Neo4jClient.from_settings()
        client.connect()

        GraphSchema.create_schema(client)

        console.print("[bold green]✓ Schema created successfully![/bold green]")

        client.close()

    except Exception as e:
        console.print(f"[bold red]✗ Error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command()
def clear_database(
    confirm: bool = typer.Option(
        False,
        "--confirm",
        "-y",
        help="Confirm database clear",
    ),
) -> None:
    """Clear all data from Neo4j database."""
    setup_logging(level="INFO", log_format="console")

    if not confirm:
        console.print("[bold yellow]Warning:[/bold yellow] This will delete all data!")
        console.print("Use --confirm to proceed")
        raise typer.Exit(0)

    from uk_insurance_mdm.graph import Neo4jClient

    try:
        client = Neo4jClient.from_settings()
        client.connect()
        client.clear_database(confirm=True)
        console.print("[bold green]✓ Database cleared![/bold green]")
        client.close()

    except Exception as e:
        console.print(f"[bold red]✗ Error:[/bold red] {e}")
        raise typer.Exit(1)


@app.command()
def version() -> None:
    """Show version information."""
    console.print("[bold blue]UK Insurance MDM[/bold blue]")
    console.print("Version: 1.0.0")
    console.print("Python: " + sys.version.split()[0])


def main() -> None:
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()
