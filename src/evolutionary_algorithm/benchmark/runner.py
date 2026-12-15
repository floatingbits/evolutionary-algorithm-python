"""Benchmark runner: executes solver configurations on a shared scenario.

The runner reproduces the exact round semantics of ``Tournament`` (evolve,
then periodic cleanup) but executes its rounds one at a time so the
best-fitness history can be recorded at round granularity.

All solver configurations in a benchmark start from **the exact same
initial population**: it is generated once per ``run`` call and handed to
every configuration as a deep copy, so results are comparable
independently of how much random state earlier configurations consumed.
"""

from __future__ import annotations

import copy
import random

from evolutionary_algorithm.benchmark.model import (
    BenchmarkResult,
    BenchmarkScenario,
    SolverConfig,
    SolverRun,
)
from evolutionary_algorithm.evolution import Evolver
from evolutionary_algorithm.specimen import SpecimenCollection


class BenchmarkRunner:
    """Runs solver configurations against a benchmark scenario.

    One call produces one :class:`BenchmarkResult`; call the runner again
    with new configurations to extend a comparison, so that e.g.
    ``FractionOfBestAchieved`` targets cover the whole grid later on.
    """

    def run(
        self,
        scenario: BenchmarkScenario,
        configs: list[SolverConfig],
    ) -> BenchmarkResult:
        """Run every configuration on the scenario's problem.

        Args:
            scenario: The shared problem and protocol.
            configs: The solver configurations to compare.

        Returns:
            A result containing one ``SolverRun`` per configuration, with
            milestones resolved against the benchmark context (known
            optimum of the scenario, best value achieved by any config).
        """
        result = BenchmarkResult(scenario=scenario)

        # One shared initial population: identical starting conditions for
        # every configuration, no matter how much random state the earlier
        # configurations' runs consumed in between.
        initial_population = scenario.specimen_generator()
        rng_state = random.getstate()

        for config in configs:
            # Every configuration gets the same random stream as well, so
            # two identical configurations produce identical trajectories.
            random.setstate(rng_state)
            result.runs.append(
                self._run_config(scenario, config, copy.deepcopy(initial_population))
            )

        best_achieved = result.best_achieved()
        ground_truth = scenario.ground_truth

        for run in result.runs:
            run.milestones = self._resolve_milestones(
                scenario.targets, ground_truth, best_achieved, run.history
            )
        return result

    def _run_config(
        self,
        scenario: BenchmarkScenario,
        config: SolverConfig,
        population: SpecimenCollection,
    ) -> SolverRun:
        """Execute one configuration and record its best-fitness history.

        Args:
            scenario: The shared problem and protocol.
            config: The solver configuration to run.
            population: A private copy of the shared initial population;
                its specimens are evaluated (and their phenotypes built)
                inside the config's run so no run mutates a shared specimen.
        """
        evolver: Evolver = config.evolver_factory()

        history: list[float] = []

        # Round 0: best of the initial population (not yet evolved)
        self._evaluate_population(evolver, population)
        best = population.get_best_fitness()
        history.append(best.value if best else float("-inf"))

        for round_num in range(1, scenario.iterations + 1):
            # Same order of operations as Tournament.run()
            population = evolver.evolve(population)
            if (
                scenario.cleanup_interval
                and round_num % scenario.cleanup_interval == 0
            ):
                evolver.apply_cleanup(population)

            best = population.get_best_fitness()
            history.append(best.value if best else float("-inf"))

        return SolverRun(config_name=config.name, history=history)

    def _evaluate_population(
        self,
        evolver: Evolver,
        population: SpecimenCollection,
    ) -> None:
        """Evaluate all specimens (mirrors ``Evolver._evaluate_population``)."""
        for specimen in population:
            if specimen.fitness is None:
                if specimen.phenotype is None:
                    specimen.phenotype = evolver.phenotype_generator(specimen.genotype)
                specimen.fitness = evolver.evaluator(specimen.phenotype)

    def _resolve_milestones(
        self,
        targets: list,
        ground_truth: float | None,
        best_achieved: float | None,
        history: list[float],
    ) -> dict[str, int | None]:
        """Compute rounds-needed-to-target for one run's history.

        A milestone value of ``r`` means the target was reached at the end
        of evolution round ``r`` (``0`` would mean it was already met by
        the initial population); ``None`` means it was never reached.
        """
        milestones: dict[str, int | None] = {}
        for target in targets:
            threshold = target.resolve(ground_truth, best_achieved)
            if threshold is None:
                milestones[target.label] = None
                continue
            reached: int | None = None
            for round_num, best in enumerate(history):
                if best >= threshold:
                    reached = round_num
                    break
            milestones[target.label] = reached
        return milestones


__all__ = ["BenchmarkRunner"]
