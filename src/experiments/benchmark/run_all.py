"""CLI runner generating real benchmark, Non-IID, and ablation artifacts + docs/RESEARCH_BENCHMARKS.md."""

from pathlib import Path

from src.experiments.ablation import run_all_ablations
from src.experiments.benchmark import run_benchmark_suite, run_non_iid_suite
from src.experiments.benchmark.reporting import generate_benchmark_figures, render_benchmark_markdown


def main() -> None:
    """Execute benchmark, Non-IID, and ablation suites and export JSON/Markdown/figures."""
    out_dir = Path("results/benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)

    bench = run_benchmark_suite(
        methods=("FedAvg", "FCCL", "FCCL+", "FedHARM", "FedFoA", "MAPSeg"),
        seeds=(42, 123, 456),
        partition="dirichlet",
        rounds=2,
        num_clients=4,
        samples_per_client=48,
        heterogeneous=True,
        output_path=str(out_dir / "benchmark_suite.json"),
    )
    non_iid = run_non_iid_suite(
        method="FCCL+",
        seeds=(42, 123, 456),
        rounds=2,
        num_clients=4,
        samples_per_client=48,
        output_path=str(out_dir / "non_iid_suite.json"),
    )
    ablations = run_all_ablations(
        seed=42,
        output_path=str(out_dir / "ablation_studies.json"),
    )

    md = render_benchmark_markdown(bench, non_iid, ablations)
    docs_out = Path("docs/RESEARCH_BENCHMARKS.md")
    docs_out.parent.mkdir(parents=True, exist_ok=True)
    docs_out.write_text(md, encoding="utf-8")
    generate_benchmark_figures(bench, ablations, Path("results/figures"))
    print("Generated benchmark JSONs, docs/RESEARCH_BENCHMARKS.md, and benchmark figures.")


if __name__ == "__main__":
    main()
