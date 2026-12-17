"""Read the bundled networks and recompute annual costs from heat duties and temperatures."""

from lelmin.benchmarks import load_benchmark_bks
from lelmin.problems.hen.standalone_verify import verify_solution_record
from lelmin.tools.paths import asset_root


def main() -> None:
    networks = load_benchmark_bks(asset_root(), "hen")["records"]
    print(f"{'Network':<12}{'Units':>6}{'TAC (USD/year)':>20}")
    for network in networks:
        result = verify_solution_record(network)
        if not result["feasible"] or not result["record_consistent"]:
            raise ValueError(f"Check the input data for {network['instance']}")
        print(f"{network['case_name']:<12}{len(network['exchangers']):>6}{result['tac']:>20,.2f}")


if __name__ == "__main__":
    main()
