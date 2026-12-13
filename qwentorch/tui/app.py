"""Ratatui renderer, background job controller, and terminal event loop for `uv run app`."""

import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from pyratatui import (
    Bar,
    BarChart,
    BarGroup,
    Block,
    BorderType,
    Color,
    Constraint,
    Direction,
    Frame,
    Gauge,
    Layout,
    List,
    ListItem,
    ListState,
    Paragraph,
    Rect,
    Row,
    Sparkline,
    Style,
    Table,
    TableState,
    Tabs,
    Terminal,
)

from qwentorch.runs import DEFAULT_DATASETS_ROOT, DEFAULT_MODELS_ROOT, DEFAULT_RESULTS_ROOT
from qwentorch.tui.state import (
    HOME_MENU_ITEMS,
    SCREEN_ORDER,
    SCREEN_TITLES,
    JobSnapshot,
    Screen,
    TUIAction,
    TUIState,
)

if TYPE_CHECKING:
    from qwentorch.engine.posttrain import PostTrainStepMetrics
    from qwentorch.engine.pretrain import PretrainStepMetrics


def _rounded_block(title: str, *, active: bool = False) -> Block:
    border_color = Color.cyan() if active else Color.dark_gray()
    return Block().bordered().border_type(BorderType.Rounded).title(f" {title} ").border_style(Style().fg(border_color))


def _scale_sparkline(values: list[float]) -> list[int]:
    if not values:
        return [0]
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1e-9:
        return [50 for _ in values]
    return [max(1, int(round(100.0 * (val - lo) / span))) for val in values]


def _render_header(frame: Frame, area: Rect, state: TUIState) -> None:
    titles = [SCREEN_TITLES[screen] for screen in SCREEN_ORDER]
    tabs = (
        Tabs(titles)
        .select(state.screen.value)
        .block(_rounded_block("Qwen4-35B-A3B to PyTorch", active=True))
        .style(Style().fg(Color.gray()))
        .highlight_style(Style().fg(Color.cyan()).bold())
        .divider(" | ")
    )
    frame.render_widget(tabs, area)


def _render_footer(frame: Frame, area: Rect, state: TUIState, job: JobSnapshot) -> None:
    if state.screen == Screen.PROMPT and state.prompt_editing:
        keys = "Type prompt | Backspace delete | Enter generate | Esc done editing | Ctrl+C exit"
    elif state.is_editing_steps():
        keys = "Type positive integer | Backspace delete | Enter apply | Esc cancel | Ctrl+C exit"
    elif state.is_on_steps_field():
        keys = "Up/Down move | Left/Right presets | Enter or 0-9 steps | Backspace home | q quit | Ctrl+C exit"
    else:
        keys = "Up/Down move | Left/Right tabs/adjust | Space toggle | Enter select | Backspace home | q quit | Ctrl+C exit"

    validation_error = state.active_steps_error()
    if validation_error is not None:
        status_line = f"[INVALID] {validation_error}\n{keys}"
        style = Style().fg(Color.light_red())
    else:
        status_line = f"[{job.status.upper()}] {job.message}\n{keys}"
        style = Style().fg(Color.white())
    frame.render_widget(
        Paragraph.from_string(status_line).block(_rounded_block("Status & Controls")).style(style),
        area,
    )


def _render_home(frame: Frame, area: Rect, state: TUIState, job: JobSnapshot) -> None:
    columns = Layout().direction(Direction.Horizontal).constraints([Constraint.percentage(52), Constraint.percentage(48)]).split(area)

    items = [ListItem(f"{title}\n  {desc}") for title, desc, _ in HOME_MENU_ITEMS]
    menu = List(items).block(_rounded_block("Workspace Actions", active=True)).highlight_style(Style().fg(Color.black()).bg(Color.cyan()).bold()).highlight_symbol("> ")
    list_state = ListState()
    list_state.select(state.home_index)
    frame.render_stateful_list(menu, columns[0], list_state)

    latest_summary = state.runs[0].paths.run_id if state.runs else "(none yet)"
    overview = (
        "Architecture: Qwen4-35B-A3B Topology (PyTorch)\n"
        "  - Hybrid 3:1 attention: Gated DeltaNet + Qwen Sparse Attention\n"
        "  - Gated Residuals (4 parallel hyper-connection streams)\n"
        "  - Per-Layer N-gram Embeddings (PLE) + Sparse MoE + Shared Expert\n\n"
        f"Datasets discovered: {len(state.datasets)} in {state.datasets_root}/\n"
        f"Saved snapshots:     {len(state.runs)} in {state.models_root}/\n"
        f"Latest run:          {latest_summary}\n"
        f"Active job:          {job.status} ({job.kind or 'none'})"
    )
    frame.render_widget(
        Paragraph.from_string(overview).block(_rounded_block("Overview")).wrap(True),
        columns[1],
    )


def _render_form_list(frame: Frame, area: Rect, title: str, fields: list[tuple[str, str]], selected_idx: int) -> None:
    items = [ListItem(f"{label:<12}  {value}") for label, value in fields]
    widget = List(items).block(_rounded_block(title, active=True)).highlight_style(Style().fg(Color.black()).bg(Color.cyan()).bold()).highlight_symbol("> ")
    list_state = ListState()
    list_state.select(selected_idx)
    frame.render_stateful_list(widget, area, list_state)


def _render_live_telemetry(
    frame: Frame,
    area: Rect,
    job: JobSnapshot,
    *,
    stage_kind: str,
    planned_steps: int,
) -> None:
    rows = Layout().direction(Direction.Vertical).constraints([Constraint.length(3), Constraint.length(7), Constraint.fill(1)]).split(area)

    matches_stage = job.kind == stage_kind and job.max_steps > 0
    if matches_stage:
        shown_step = job.step
        shown_total = job.max_steps
        ratio = min(1.0, max(0.0, shown_step / shown_total))
        loss_txt = f"loss={job.latest_loss:.4f}" if job.latest_loss is not None else "loss=--"
        extra = ""
        if job.latest_val_loss is not None:
            extra = f" | val={job.latest_val_loss:.4f}"
        elif job.latest_margin is not None:
            acc_txt = f" | acc={job.latest_accuracy:.0%}" if job.latest_accuracy is not None else ""
            extra = f" | margin={job.latest_margin:+.3f}{acc_txt}"
        loss_history = job.loss_history
        expert_utilization = job.expert_utilization
    else:
        shown_step = 0
        shown_total = planned_steps
        ratio = 0.0
        loss_txt = "loss=--"
        extra = ""
        loss_history = []
        expert_utilization = []

    gauge = Gauge().block(_rounded_block("Progress")).ratio(ratio).label(f"Step {shown_step}/{shown_total} | {loss_txt}{extra}").gauge_style(Style().fg(Color.cyan()))
    frame.render_widget(gauge, rows[0])

    sparkline = Sparkline().block(_rounded_block("Loss History")).data(_scale_sparkline(loss_history)).style(Style().fg(Color.green()))
    frame.render_widget(sparkline, rows[1])

    if expert_utilization:
        bars = [Bar(int(round(share * 1000.0)), label=f"E{idx}") for idx, share in enumerate(expert_utilization[:16])]
        chart = BarChart().block(_rounded_block("MoE Expert Share (x1000)")).data(BarGroup(bars)).bar_width(4).bar_gap(1).bar_style(Style().fg(Color.yellow()))
        frame.render_widget(chart, rows[2])
    else:
        details = f"Selected total: {planned_steps} optimizer steps.\nStart a run to stream live loss curves, MoE expert routing shares, and matplotlib plots."
        if matches_stage and job.run_id:
            plots_text = ", ".join(job.plots) if job.plots else "(pending)"
            details = f"Last run: {job.run_id}\nCompleted steps: {job.step}/{job.max_steps}\nPlots: {plots_text}"
        frame.render_widget(Paragraph.from_string(details).block(_rounded_block("Run Telemetry")).wrap(True), rows[2])


def _render_train(frame: Frame, area: Rect, state: TUIState, job: JobSnapshot) -> None:
    columns = Layout().direction(Direction.Horizontal).constraints([Constraint.percentage(45), Constraint.percentage(55)]).split(area)
    _render_form_list(frame, columns[0], "Pre-Training Setup", state.train_fields(), state.train_field_index)
    _render_live_telemetry(frame, columns[1], job, stage_kind="pretrain", planned_steps=state.train_steps)


def _render_posttrain(frame: Frame, area: Rect, state: TUIState, job: JobSnapshot) -> None:
    columns = Layout().direction(Direction.Horizontal).constraints([Constraint.percentage(45), Constraint.percentage(55)]).split(area)
    _render_form_list(frame, columns[0], "Post-Training (SFT / DPO)", state.posttrain_fields(), state.post_field_index)
    _render_live_telemetry(frame, columns[1], job, stage_kind=state.selected_post_stage(), planned_steps=state.post_steps)


def _render_prompt(frame: Frame, area: Rect, state: TUIState, job: JobSnapshot) -> None:
    columns = Layout().direction(Direction.Horizontal).constraints([Constraint.percentage(44), Constraint.percentage(56)]).split(area)
    _render_form_list(frame, columns[0], "Prompt Controls", state.prompt_fields(), state.prompt_field_index)

    output_text = job.prompt_output if job.prompt_output else "Select a saved snapshot, edit the prompt, and press Enter on Generate Completion."
    frame.render_widget(
        Paragraph.from_string(output_text).block(_rounded_block("Generated Output", active=state.prompt_editing)).wrap(True),
        columns[1],
    )


def _render_runs(frame: Frame, area: Rect, state: TUIState) -> None:
    columns = Layout().direction(Direction.Horizontal).constraints([Constraint.percentage(58), Constraint.percentage(42)]).split(area)

    rows = [
        Row.from_strings(
            [
                rec.paths.run_id,
                rec.stage,
                str(rec.final_step) if rec.final_step is not None else "-",
                f"{rec.final_loss:.4f}" if rec.final_loss is not None else "-",
            ]
        )
        for rec in state.runs
    ]
    if not rows:
        rows = [Row.from_strings(["(no runs yet)", "-", "-", "-"])]

    table = (
        Table(
            rows,
            column_widths=[Constraint.fill(1), Constraint.length(10), Constraint.length(7), Constraint.length(9)],
            header=Row.from_strings(["Run ID", "Stage", "Steps", "Loss"]),
        )
        .block(_rounded_block("Saved Runs (Enter to Prompt, Space to Refresh)", active=True))
        .highlight_style(Style().fg(Color.black()).bg(Color.cyan()).bold())
        .highlight_symbol("> ")
    )
    table_state = TableState()
    if state.runs:
        table_state.select(state.runs_index)
    frame.render_stateful_table(table, columns[0], table_state)

    if state.runs:
        selected = state.runs[state.runs_index]
        plots_block = "\n".join(f"  - {name}" for name in selected.plots) if selected.plots else "  (no PNG plots)"
        lineage = selected.base_run_id or "(from scratch)"
        detail = (
            f"Run ID:     {selected.paths.run_id}\n"
            f"Stage:      {selected.stage}\n"
            f"Steps:      {selected.final_step if selected.final_step is not None else '-'}\n"
            f"Base Run:   {lineage}\n"
            f"Snapshot:   {selected.paths.model_dir}\n"
            f"Results:    {selected.paths.results_dir}\n\n"
            f"Plots:\n{plots_block}"
        )
    else:
        detail = "No runs saved under ./models/ yet.\nSwitch to Pre-Train and launch a run."

    frame.render_widget(Paragraph.from_string(detail).block(_rounded_block("Run Details")).wrap(True), columns[1])


def render_frame(frame: Frame, state: TUIState) -> None:
    """Render the active TUI screen into a Ratatui `Frame`."""
    job = state.snapshot_job()
    sections = Layout().direction(Direction.Vertical).constraints([Constraint.length(3), Constraint.fill(1), Constraint.length(4)]).split(frame.area)
    _render_header(frame, sections[0], state)

    if state.screen == Screen.HOME:
        _render_home(frame, sections[1], state, job)
    elif state.screen == Screen.TRAIN:
        _render_train(frame, sections[1], state, job)
    elif state.screen == Screen.POSTTRAIN:
        _render_posttrain(frame, sections[1], state, job)
    elif state.screen == Screen.PROMPT:
        _render_prompt(frame, sections[1], state, job)
    else:
        _render_runs(frame, sections[1], state)

    _render_footer(frame, sections[2], state, job)


class TUIController:
    """Executes background ML jobs requested by `TUIState` without blocking the UI thread."""

    def __init__(self, state: TUIState) -> None:
        self.state = state
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

    def request_stop(self) -> None:
        self._stop_event.set()
        if self.state.is_job_running():
            self.state.update_job(message="Stopping job at end of current step...")

    def wait_for_worker(self, timeout: float | None = None) -> None:
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=timeout)

    def dispatch(self, action: TUIAction) -> bool:
        """Handle an action; return True if the TUI loop should exit."""
        if action in (TUIAction.QUIT, TUIAction.ABORT_CTRL_C):
            self.request_stop()
            return True
        if action == TUIAction.REFRESH:
            self.state.refresh_workspace()
            return False
        if action == TUIAction.STOP_JOB:
            self.request_stop()
            return False
        if action == TUIAction.START_PRETRAIN:
            self._launch_pretrain()
            return False
        if action == TUIAction.START_POSTTRAIN:
            self._launch_posttrain()
            return False
        if action == TUIAction.RUN_PROMPT:
            self._launch_prompt()
            return False
        return False

    def _start_worker(self, target: object) -> None:
        if self.state.is_job_running():
            self.state.update_job(message="Another job is already running; stop it first.")
            return
        self._stop_event.clear()
        assert callable(target)
        worker = threading.Thread(target=target, daemon=True)
        self._worker = worker
        worker.start()

    def _launch_pretrain(self) -> None:
        if self.state.is_job_running():
            self.state.update_job(message="Another job is already running; stop it first.")
            return
        try:
            config = self.state.build_pretrain_config()
        except ValueError as exc:
            self.state.train_steps_error = str(exc)
            self.state.update_job(status="error", message=f"Invalid pre-train config: {exc}")
            return

        def _worker() -> None:
            self.state.update_job(
                status="running",
                kind="pretrain",
                step=0,
                max_steps=config.max_steps,
                latest_loss=None,
                latest_val_loss=None,
                latest_margin=None,
                latest_accuracy=None,
                loss_history=[],
                expert_utilization=[],
                plots=[],
                message=f"Pre-training {config.preset} ({config.tokenizer}) for {config.max_steps} steps...",
            )

            def _on_step(metrics: PretrainStepMetrics) -> None:
                self.state.append_loss_point(metrics.ce_loss)
                self.state.update_job(
                    step=metrics.step,
                    latest_loss=metrics.ce_loss,
                    latest_val_loss=metrics.val_ce_loss if metrics.val_ce_loss is not None else self.state.snapshot_job().latest_val_loss,
                    tokens_per_sec=metrics.tokens_per_sec,
                    expert_utilization=list(metrics.expert_utilization),
                    message=f"Pre-training step {metrics.step}/{config.max_steps} | ce={metrics.ce_loss:.4f} | {metrics.tokens_per_sec:.0f} tok/s",
                )

            try:
                from qwentorch.engine.pretrain import run_pretrain

                result = run_pretrain(
                    config,
                    models_root=self.state.models_root,
                    results_root=self.state.results_root,
                    datasets_root=self.state.datasets_root,
                    on_step=_on_step,
                    stop_event=self._stop_event,
                )
                status = "stopped" if self._stop_event.is_set() else "done"
                self.state.update_job(
                    status=status,
                    step=result.final_step,
                    run_id=result.run_paths.run_id,
                    plots=[path.name for path in result.plot_paths],
                    message=f"Saved {result.run_paths.run_id} ({result.final_step}/{config.max_steps} steps, {len(result.plot_paths)} plots in results/).",
                )
                self.state.refresh_workspace()
            except Exception as exc:
                self.state.update_job(status="error", message=f"Pre-train error: {exc}")

        self._start_worker(_worker)

    def _launch_posttrain(self) -> None:
        if self.state.is_job_running():
            self.state.update_job(message="Another job is already running; stop it first.")
            return
        try:
            config = self.state.build_posttrain_config()
        except ValueError as exc:
            self.state.post_steps_error = str(exc)
            self.state.update_job(status="error", message=f"Invalid post-train config: {exc}")
            return

        def _worker() -> None:
            self.state.update_job(
                status="running",
                kind=config.stage,
                step=0,
                max_steps=config.max_steps,
                latest_loss=None,
                latest_val_loss=None,
                latest_margin=None,
                latest_accuracy=None,
                loss_history=[],
                expert_utilization=[],
                plots=[],
                message=f"Running {config.stage.upper()} post-training for {config.max_steps} steps...",
            )

            def _on_step(metrics: PostTrainStepMetrics) -> None:
                self.state.append_loss_point(metrics.primary_loss)
                self.state.update_job(
                    step=metrics.step,
                    latest_loss=metrics.primary_loss,
                    latest_margin=metrics.reward_margin,
                    latest_accuracy=metrics.preference_accuracy,
                    expert_utilization=list(metrics.expert_utilization),
                    message=f"{config.stage.upper()} step {metrics.step}/{config.max_steps} | loss={metrics.primary_loss:.4f}",
                )

            try:
                from qwentorch.engine.posttrain import run_posttrain

                result = run_posttrain(
                    config,
                    models_root=self.state.models_root,
                    results_root=self.state.results_root,
                    datasets_root=self.state.datasets_root,
                    on_step=_on_step,
                    stop_event=self._stop_event,
                )
                status = "stopped" if self._stop_event.is_set() else "done"
                self.state.update_job(
                    status=status,
                    step=result.final_step,
                    run_id=result.run_paths.run_id,
                    plots=[path.name for path in result.plot_paths],
                    message=f"Saved {config.stage.upper()} run {result.run_paths.run_id} ({result.final_step}/{config.max_steps} steps).",
                )
                self.state.refresh_workspace()
            except Exception as exc:
                self.state.update_job(status="error", message=f"Post-train error: {exc}")

        self._start_worker(_worker)

    def _launch_prompt(self) -> None:
        run_id = self.state.selected_prompt_run_id()
        prompt_text = self.state.prompt_text
        config = self.state.build_generate_config()

        def _worker() -> None:
            self.state.update_job(
                status="running",
                kind="prompt",
                prompt_output=prompt_text,
                message=f"Generating from {run_id or 'latest'}...",
            )
            try:
                from qwentorch.engine.generate import generate_from_run

                result = generate_from_run(
                    prompt_text,
                    config,
                    run_id=run_id,
                    models_root=self.state.models_root,
                    results_root=self.state.results_root,
                    on_token=self.state.append_prompt_chunk,
                )
                self.state.update_job(
                    status="done",
                    run_id=result.run_id,
                    tokens_per_sec=result.tokens_per_sec,
                    message=f"Generated {len(result.generated_token_ids)} tokens at {result.tokens_per_sec:.1f} tok/s ({result.run_id}).",
                )
            except Exception as exc:
                self.state.update_job(status="error", message=f"Prompt error: {exc}")

        self._start_worker(_worker)


def run_tui(
    *,
    models_root: Path = DEFAULT_MODELS_ROOT,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    fps: float = 20.0,
) -> int:
    """Launch the interactive Ratatui TUI without mouse capture and with native Ctrl-C exit."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("Error: `uv run app` requires an interactive terminal (TTY).", file=sys.stderr)
        return 1

    state = TUIState(models_root=models_root, results_root=results_root, datasets_root=datasets_root)
    controller = TUIController(state)
    timeout_ms = max(10, int(1000.0 / max(1.0, fps)))
    exit_code = 0

    try:
        with Terminal() as term:
            while True:
                term.draw(lambda frame: render_frame(frame, state))
                ev = term.poll_event(timeout_ms=timeout_ms)
                if ev is None:
                    continue
                action = state.handle_key(ev.code, ctrl=ev.ctrl)
                if action is None:
                    continue
                if controller.dispatch(action):
                    if action == TUIAction.ABORT_CTRL_C:
                        exit_code = 130
                    break
    except KeyboardInterrupt:
        controller.request_stop()
        exit_code = 130
    finally:
        controller.request_stop()

    return exit_code
