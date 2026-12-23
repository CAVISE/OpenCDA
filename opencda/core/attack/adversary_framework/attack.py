"""Generic runtime attack object backed by a structured attack spec."""

from __future__ import annotations

from .command_runtime import bind_command_observers

import logging
from typing import Any

from opencda.core.application.behavior.behavior_service_protocol import BehaviorService
from opencda.scenario_testing.types import SimulationSnapshot

from .attack_stage_protocol import AttackStage
from .condition_evaluator import evaluate_condition
from .history import ExecutionHistory
from .models import AttackSpec, AttackStageResult, RuntimeStatus, StageRuntime, Status
from .models.config_error import ConfigError, at_config_path
from .stage_registry import AttackStageRegistry
from .utils import ServiceResolver, match_services, resolve_targets as resolve_configured_targets

logger = logging.getLogger("cavise.opencda.opencda.core.attack.adversary_framework.attack")


class Attack:
    """Generic attack runtime built entirely from an `AttackSpec`."""

    attack_name: str
    spec: AttackSpec
    stages: tuple[AttackStage, ...]
    is_active: bool
    status: RuntimeStatus
    previous_status: RuntimeStatus
    stage_runtimes: tuple[StageRuntime, ...]

    def __init__(self, spec: AttackSpec, stages: tuple[AttackStage, ...]) -> None:
        if len(spec.stages) != len(stages):
            raise ValueError(f"Attack '{spec.name}' defines {len(spec.stages)} stage specs, but received {len(stages)} runtime stage instances.")

        stage_ids: set[str] = set()
        for index, stage_spec in enumerate(spec.stages):
            if stage_spec.id in stage_ids:
                raise ConfigError(f"stages[{index}].id", f"Duplicate stage id '{stage_spec.id}'.")
            stage_ids.add(stage_spec.id)

        self.attack_name = spec.name
        self.history = ExecutionHistory(spec.name)
        self.spec = spec
        self.stages = stages
        self.is_active = False
        self.status = RuntimeStatus.INACTIVE
        self.previous_status = RuntimeStatus.INACTIVE
        self.stage_runtimes = tuple(StageRuntime(spec=stage_spec, stage=stage) for stage_spec, stage in zip(spec.stages, stages, strict=True))
        bind_command_observers(self)

    @classmethod
    def from_spec(cls, spec: AttackSpec) -> Attack:
        """Build a generic runtime attack from config and stage registry."""
        stages = []
        for index, stage_spec in enumerate(spec.stages):
            with at_config_path(f"stages[{index}]"):
                kwargs = {"params": stage_spec.params} if stage_spec.params is not None else {}
                try:
                    stage = AttackStageRegistry.create_stage(stage_spec.type, capabilities=stage_spec.capabilities, **kwargs)
                except KeyError as exc:
                    if stage_spec.type in AttackStageRegistry.list_stages():
                        raise
                    raise ConfigError("type", f"Unknown stage type '{stage_spec.type}'.") from exc
                stages.append(stage)
        return cls(spec=spec, stages=tuple(stages))

    def mark_started(self) -> None:
        """Start a fresh run, including after a previous terminal state."""
        if not self.is_active:
            # Reset transitions belong to the new run, never to a closed activation.
            self.history.start_activation()
            self.reset_runtime()
        self.is_active = True
        self._set_attack_status(RuntimeStatus.STARTED)

    def mark_active(self) -> None:
        """Mark attack runtime as active."""
        self.is_active = True
        self._set_attack_status(RuntimeStatus.ACTIVE)

    def mark_succeeded(self) -> None:
        """Mark attack runtime as completed successfully."""
        self._cleanup_stages()
        self.is_active = False
        self._set_attack_status(RuntimeStatus.SUCCESS)

    def mark_failed(self) -> None:
        """Mark attack runtime as failed."""
        self._cleanup_stages()
        self.is_active = False
        self._set_attack_status(RuntimeStatus.FAIL)

    def mark_stopped(self) -> None:
        """Mark attack runtime as stopped."""
        self._cleanup_stages()
        self.is_active = False
        self._set_attack_status(RuntimeStatus.STOPPED)

    def reset_runtime(self) -> None:
        """Reset attack and stage runtime state."""
        self._cleanup_stages()
        self.is_active = False
        self._set_attack_status(RuntimeStatus.INACTIVE)
        for stage_runtime in self.stage_runtimes:
            self._set_stage_status(stage_runtime, RuntimeStatus.INACTIVE)
            stage_runtime.last_result = None

    def get_stage_runtime(self, stage_id: str) -> StageRuntime:  # noqa: DC04
        """Return runtime state for a configured stage by id."""
        for stage_runtime in self.stage_runtimes:
            if stage_runtime.spec.id == stage_id:
                return stage_runtime

        raise KeyError(f"Attack '{self.attack_name}' does not define stage id '{stage_id}'.")

    def get_stage_history(self) -> tuple[AttackStageResult, ...]:
        """Return the latest result per stage. See history.events for chronological evidence."""
        return tuple(stage_runtime.last_result for stage_runtime in self.stage_runtimes if stage_runtime.last_result is not None)

    def should_start(
        self,
        previous_snapshot: SimulationSnapshot | None,
        current_snapshot: SimulationSnapshot,
    ) -> bool:
        """Return whether the attack should start on this tick."""
        if self.is_active:
            return False

        return self.check_requirements(previous_snapshot, current_snapshot) and self.check_start_trigger(
            previous_snapshot,
            current_snapshot,
        )

    def should_stop(
        self,
        previous_snapshot: SimulationSnapshot | None,
        current_snapshot: SimulationSnapshot,
    ) -> bool:
        """Return whether the attack should stop on this tick."""
        if not self.is_active:
            return False

        return self.check_stop_trigger(previous_snapshot, current_snapshot)

    def deactivate(self) -> None:
        """Deactivate all stages and reset runtime state."""
        self.reset_runtime()

    def resolve_targets(
        self,
        current_snapshot: SimulationSnapshot,
        service_resolver: ServiceResolver,
    ) -> tuple[BehaviorService[Any, Any], ...]:
        """Resolve live target services according to `spec.targets`."""
        return resolve_configured_targets(
            self.spec.targets,
            current_snapshot,
            service_resolver,
            attack_name=self.attack_name,
        )

    def run_stage_lifecycle(
        self,
        previous_snapshot: SimulationSnapshot | None,
        current_snapshot: SimulationSnapshot,
        available_services: tuple[BehaviorService[Any, Any], ...],
    ) -> tuple[AttackStageResult, ...]:
        """Advance stage runtime according to configured/default lifecycle rules."""
        try:
            self.set_simulation_tick(current_snapshot.tick)
            return self._run_stage_lifecycle(previous_snapshot, current_snapshot, available_services)
        except Exception:
            self.mark_failed()
            raise

    def set_simulation_tick(self, tick: int) -> None:
        """Update stages that use simulation time, including before activation."""
        self.history.tick = tick
        for stage in self.stages:
            set_tick = getattr(stage, "set_simulation_tick", None)
            if callable(set_tick):
                set_tick(tick)

    def _run_stage_lifecycle(
        self,
        previous_snapshot: SimulationSnapshot | None,
        current_snapshot: SimulationSnapshot,
        available_services: tuple[BehaviorService[Any, Any], ...],
    ) -> tuple[AttackStageResult, ...]:
        emitted_results: list[AttackStageResult] = []

        for stage_runtime in self.stage_runtimes:
            if stage_runtime.status != RuntimeStatus.ACTIVE:
                continue

            stop_trigger = stage_runtime.spec.stage_stop_trigger
            if stop_trigger is None:
                continue

            if self._evaluate_condition(stop_trigger, previous_snapshot, current_snapshot):
                self._deactivate_stage(stage_runtime)
                stop_result = AttackStageResult(
                    stage_name=stage_runtime.stage.stage_name,
                    status=Status.SUCCESS,
                    reason="Stage stop trigger satisfied.",
                )
                stage_runtime.last_result = stop_result
                self._set_stage_status(stage_runtime, RuntimeStatus.SUCCESS)
                self._log_stage_result(stage_runtime, stop_result)
                emitted_results.append(stop_result)

        progress = True
        while progress:
            progress = False
            for index, stage_runtime in enumerate(self.stage_runtimes):
                if stage_runtime.status != RuntimeStatus.INACTIVE:
                    continue

                if stage_runtime.spec.requirements is not None and not self._evaluate_condition(
                    stage_runtime.spec.requirements,
                    previous_snapshot,
                    current_snapshot,
                ):
                    continue

                if not self._should_start_stage(index, stage_runtime, previous_snapshot, current_snapshot):
                    continue

                matches = match_services(available_services, stage_runtime.stage.capabilities)
                # The resolver can return the same instance more than once. Preserve distinct services and order.
                matched_services = tuple({id(service): service for service in matches}.values())
                if not matched_services:
                    configured_capabilities = ", ".join(capability.value for capability in stage_runtime.stage.capabilities)
                    fail_result = AttackStageResult(
                        stage_name=stage_runtime.stage.stage_name,
                        status=Status.FAIL,
                        reason=(f"No services matched configured capabilities [{configured_capabilities}] for stage '{stage_runtime.spec.id}'."),
                    )
                    stage_runtime.last_result = fail_result
                    self._set_stage_status(stage_runtime, RuntimeStatus.FAIL)
                    self._log_stage_result(stage_runtime, fail_result)
                    self.mark_failed()
                    emitted_results.append(fail_result)
                    return tuple(emitted_results)

                try:
                    stage_result = stage_runtime.stage.execute(matched_services)
                except Exception:
                    self._set_stage_status(stage_runtime, RuntimeStatus.FAIL)
                    raise
                stage_runtime.last_result = stage_result
                self._log_stage_result(stage_runtime, stage_result)
                emitted_results.append(stage_result)

                if stage_result.status == Status.FAIL:
                    self._set_stage_status(stage_runtime, RuntimeStatus.FAIL)
                    self.mark_failed()
                    return tuple(emitted_results)

                if stage_result.status == Status.STOP:
                    self._set_stage_status(stage_runtime, RuntimeStatus.STOPPED)
                    self.mark_stopped()
                    return tuple(emitted_results)

                if stage_runtime.spec.stage_stop_trigger is None and not getattr(stage_runtime.stage, "persistent_effect", False):
                    self._deactivate_stage(stage_runtime)
                    self._set_stage_status(stage_runtime, RuntimeStatus.SUCCESS)
                else:
                    self._set_stage_status(stage_runtime, RuntimeStatus.ACTIVE)

                progress = True

        if self.stage_runtimes and all(stage_runtime.status == RuntimeStatus.SUCCESS for stage_runtime in self.stage_runtimes):
            self.mark_succeeded()

        return tuple(emitted_results)

    def check_requirements(
        self,
        previous_snapshot: SimulationSnapshot | None,
        current_snapshot: SimulationSnapshot,
    ) -> bool:
        """Evaluate attack-level requirements against the environment."""
        requirements = self.spec.requirements
        if requirements is None:
            return True
        return evaluate_condition(self, requirements, previous_snapshot, current_snapshot)

    def check_start_trigger(
        self,
        previous_snapshot: SimulationSnapshot | None,
        current_snapshot: SimulationSnapshot,
    ) -> bool:
        """Evaluate attack start trigger."""
        start_trigger = self.spec.start_trigger
        if start_trigger is None:
            return False
        return evaluate_condition(self, start_trigger, previous_snapshot, current_snapshot)

    def check_stop_trigger(
        self,
        previous_snapshot: SimulationSnapshot | None,
        current_snapshot: SimulationSnapshot,
    ) -> bool:
        """Evaluate attack stop trigger."""
        stop_trigger = self.spec.stop_trigger
        if stop_trigger is None:
            return False
        return evaluate_condition(self, stop_trigger, previous_snapshot, current_snapshot)

    def _should_start_stage(
        self,
        index: int,
        stage_runtime: StageRuntime,
        previous_snapshot: SimulationSnapshot | None,
        current_snapshot: SimulationSnapshot,
    ) -> bool:
        start_trigger = stage_runtime.spec.stage_start_trigger
        if start_trigger is not None:
            return evaluate_condition(self, start_trigger, previous_snapshot, current_snapshot)

        if index == 0:
            return self.is_active

        previous = self.stage_runtimes[index - 1]
        # Persistent stages without a stop condition allow the sequence to advance
        # after installation, but retain their effects until the attack stops.
        return previous.status == RuntimeStatus.SUCCESS or (
            previous.status == RuntimeStatus.ACTIVE
            and previous.spec.stage_stop_trigger is None
            and previous.last_result is not None
            and previous.last_result.status == Status.SUCCESS
        )

    def _evaluate_condition(
        self,
        condition: Any,
        previous_snapshot: SimulationSnapshot | None,
        current_snapshot: SimulationSnapshot,
    ) -> bool:
        return evaluate_condition(self, condition, previous_snapshot, current_snapshot)

    def _cleanup_stages(self) -> None:
        """Attempt every cleanup even when a custom stage raises."""
        for stage_runtime in reversed(self.stage_runtimes):
            try:
                self._deactivate_stage(stage_runtime)
            except Exception:
                logger.exception("Failed to deactivate stage '%s'.", stage_runtime.spec.id)
            if stage_runtime.status == RuntimeStatus.ACTIVE:
                self._set_stage_status(stage_runtime, RuntimeStatus.STOPPED)

    @staticmethod
    def _deactivate_stage(stage_runtime: StageRuntime) -> None:
        deactivate = getattr(stage_runtime.stage, "deactivate", None)
        if callable(deactivate):
            deactivate()

    def _set_attack_status(self, status: RuntimeStatus) -> None:
        if self.status != status:
            self.history.record("attack_status", status.value)
            logger.debug(
                "Attack '%s' status changed: %s -> %s.",
                self.attack_name,
                self.status.value,
                status.value,
            )
        self.previous_status = self.status
        self.status = status

    def _set_stage_status(self, stage_runtime: StageRuntime, status: RuntimeStatus) -> None:
        if stage_runtime.status != status:
            self.history.record("stage_status", status.value, stage_runtime)
            logger.debug(
                "Attack '%s' stage '%s' status changed: %s -> %s.",
                self.attack_name,
                stage_runtime.spec.id,
                stage_runtime.status.value,
                status.value,
            )
        stage_runtime.previous_status = stage_runtime.status
        stage_runtime.status = status

    def _log_stage_result(self, stage_runtime: StageRuntime, stage_result: AttackStageResult) -> None:
        self.history.record("stage_result", stage_result.status.value, stage_runtime, reason=stage_result.reason)
        log_message = "Attack '%s' stage '%s' emitted result: status=%s, stage_name=%s, reason=%s."
        log_args = (
            self.attack_name,
            stage_runtime.spec.id,
            stage_result.status.value,
            stage_result.stage_name,
            stage_result.reason,
        )
        if stage_result.status == Status.FAIL:
            logger.warning(log_message, *log_args)
            return
        logger.debug(log_message, *log_args)
