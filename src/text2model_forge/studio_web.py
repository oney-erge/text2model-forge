"""Local-first browser UI for Text2Model Forge Studio runs and human gates."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import email
import html
import io
import json
import mimetypes
import os
import re
import time
import tomllib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import socket
from typing import Any, NamedTuple
from urllib.parse import parse_qs, quote, unquote, urlparse
import urllib.request
import uuid
import webbrowser

from PIL import Image

from .config import load_local_config, worker_binding
from .model_installer import ModelInstaller, catalog_model, recommended_models
from .hardware import detect_hardware, recommend_stack
from .manifests import load_manifests, preflight
from .paths import resource_root
from .reviewer_provider import CLOUD_REVIEWERS, cloud_provider, connect_cloud, reviewer_models
from .run_policy import INTENDED_USE_OUTPUT_BUDGETS
from .settings import profiles_dir, resolve_settings, studio_overrides
from .studio_models import utc_now
from .make import DEFAULT_IMAGE_BRIEF
from .studio_application import StudioApplication
from .studio_inspect import parameter_template, parse_stage_parameters, reviewer_workflow
from .studio_pipeline import StudioCoordinator
from .run_report import repairs_block, requirements_block
from .studio_store import StudioConflictError, StudioStore
from .studio_ui_assets import MODERN_STYLE


_LOGO_SVG_BODY = (
    '<rect x="2" y="2" width="28" height="28" rx="7" fill="#182126" '
    'stroke="#45728b" stroke-width="2"/>'
    '<path d="M17 6 9 18h5l-1.5 8L22 14h-5l2-8z" fill="#dc6837"/>'
)
_FAVICON = (
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">{_LOGO_SVG_BODY}</svg>'
).encode("utf-8")


def _page(title: str, body: str) -> bytes:
    viewer_script = (
        '<script type=module src="/static/model-viewer-4.4.0.min.js"></script>'
        if "<model-viewer " in body else ""
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset=utf-8>'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title>"
        '<link rel="icon" href="/favicon.ico" type="image/svg+xml">'
        f"<style>{MODERN_STYLE}</style></head>"
        '<body><a class="skip-link" href="#main-content">Skip to content</a>'
        '<header class="app-header"><div class="header-inner">'
        '<a class="brand" href="/" aria-label="Text2Model Forge Studio home">'
        f'<svg class=logo viewBox="0 0 32 32" width="28" height="28" aria-hidden="true">{_LOGO_SVG_BODY}</svg>'
        '<span class="brand-text">Text2Model Forge</span><span class="brand-kicker">Studio</span></a>'
        '<nav class="desktop-nav" aria-label="Primary">'
        '<a href="/">Projects</a><a href="/new">Create</a><a href="/programs">Editable assets</a><a href="/setup">Set up</a><a href="/doctor">System</a>'
        '<details class="nav-popover"><summary>Developer</summary><div class="nav-popover-menu">'
        '<a href="/golden">Golden corpus</a><a href="/api/v1/projects">Projects API</a>'
        '</div></details></nav>'
        '<div id=active-runs class=active-runs aria-live=polite aria-label="Active projects"></div>'
        '<details class="mobile-nav"><summary aria-label="Navigation">Menu</summary>'
        '<nav class="nav-popover-menu" aria-label="Mobile">'
        '<a href="/">Projects</a><a href="/new">Create</a><a href="/programs">Editable assets</a><a href="/setup">Set up</a><a href="/doctor">System</a>'
        '<a href="/golden">Golden corpus</a></nav></details>'
        '</div></header><main id="main-content" class="wrap">'
        f'{body}</main>{viewer_script}'
        '<script src="/static/active-runs.js" defer></script></body></html>'
    ).encode("utf-8")


# Polls /api/run/<id> while a stage is running and updates the active stage's
# progress bar and status text in place. The CSP has no 'unsafe-inline' on
# script-src (default-src 'self' covers same-origin <script src>, not inline
# blocks), so this must be served as a real same-origin file, not embedded --
# see build_server()'s CSP header. A full <meta http-equiv=refresh> reload
# used to do this job, but it reset scroll position every five seconds on any
# long-running stage; this only reloads the page when run.state or the
# current stage actually changes, and otherwise just updates numbers in place.
STUDIO_JS = """
(function () {
  function percentage(value) { return Math.round(Math.max(0, Math.min(1, value)) * 100); }

  function overallProgress(run) {
    var applicable = run.stages.filter(function (stage) { return stage.applicable; });
    if (!applicable.length) return 0;
    return applicable.reduce(function (sum, stage) { return sum + stage.progress; }, 0) / applicable.length;
  }

  function initRunProgress() {
    var hero = document.querySelector('[data-run-id]');
    if (!hero) return;
    var runId = hero.getAttribute('data-run-id');
    var knownState = hero.getAttribute('data-state');
    var knownStage = hero.getAttribute('data-current-stage');

    function apply(run) {
      if (run.state !== knownState || run.current_stage !== knownStage) {
        window.location.reload();
        return;
      }
      var stage = null;
      for (var i = 0; i < run.stages.length; i++) {
        if (run.stages[i].stage_id === run.current_stage) { stage = run.stages[i]; break; }
      }
      if (!stage) return;
      var stagePercent = percentage(stage.progress);
      var bar = document.getElementById('active-stage-bar');
      if (bar) {
        bar.style.width = stagePercent + '%';
        bar.parentNode.setAttribute('aria-valuenow', String(stagePercent));
      }
      var overallPercent = percentage(overallProgress(run));
      var overall = document.getElementById('overall-run-bar');
      if (overall) {
        overall.style.width = overallPercent + '%';
        overall.parentNode.setAttribute('aria-valuenow', String(overallPercent));
      }
      var overallLabel = document.getElementById('overall-run-label');
      if (overallLabel) overallLabel.textContent = run.state === 'awaiting_review' && overallPercent === 100
        ? '100% of work; review pending' : overallPercent + '% overall';
      var message = document.getElementById('stage-message');
      if (message) message.textContent = stage.message;
      var attempt = document.getElementById('stage-attempt');
      if (attempt) attempt.textContent = stage.iteration ? 'Attempt ' + stage.iteration : 'Waiting to start';
      var elapsed = document.getElementById('stage-elapsed');
      if (elapsed && stage.started_at) {
        var end = stage.finished_at ? Date.parse(stage.finished_at) : Date.now();
        var seconds = Math.max(0, Math.floor((end - Date.parse(stage.started_at)) / 1000));
        if (Number.isFinite(seconds)) elapsed.textContent = 'Stage time ' + seconds + 's';
      }
      var work = document.getElementById('stage-work');
      if (work) {
        var count = stage.progress_total ? ' · ' + stage.progress_current + '/' + stage.progress_total + ' ' + stage.progress_unit : '';
        work.textContent = stage.state === 'awaiting_review' ? 'Waiting for review' : stage.progress_phase + count;
      }
      var gpu = document.getElementById('gpu-run-bar');
      if (gpu && stage.gpu_total_gb) {
        var gpuUsed = stage.gpu_used_gb || 0;
        var gpuPercent = Math.round(gpuUsed / stage.gpu_total_gb * 100);
        gpu.style.width = gpuPercent + '%';
        gpu.parentNode.setAttribute('aria-valuenow', String(gpuPercent));
      }
      var gpuLabel = document.getElementById('gpu-run-label');
      if (gpuLabel && stage.gpu_total_gb) {
        gpuLabel.textContent = (stage.gpu_used_gb || 0).toFixed(1) + '/' + stage.gpu_total_gb.toFixed(1) + ' GiB';
      }
      var status = document.getElementById('status-line');
      if (status && stage.state === 'running') {
        status.textContent = 'Running ' + stage.stage_id + ' at ' + stagePercent + '%.';
      }
    }

    function poll() {
      fetch('/api/run/' + encodeURIComponent(runId), { cache: 'no-store' })
        .then(function (response) { return response.json(); })
        .then(function (run) { apply(run); window.setTimeout(poll, 4000); })
        .catch(function () { window.setTimeout(poll, 8000); });
    }

    window.setTimeout(poll, 4000);
  }

  function fillDatalist(id, values) {
    var list = document.getElementById(id);
    if (!list) return;
    while (list.firstChild) list.removeChild(list.firstChild);
    values.forEach(function (value) {
      var option = document.createElement('option');
      option.value = value;
      list.appendChild(option);
    });
  }

  function initSetupOptions() {
    const form = document.querySelector('[data-setup-options]');
    if (!form) return;
    const field = name => form.elements.namedItem(name);
    const profile = field('profile');
    const provider = field('reviewer_provider');
    const model = field('model');
    const use = field('intended_use');
    const brief = field('description');
    const picture = field('source_image');
    const status = document.getElementById('setup-service-status');
    let revision = 0;
    let options = null;

    function setHelp(select, id) {
      document.getElementById(id).textContent = select.selectedOptions[0].dataset.help || '';
    }
    function syncModel(remote) {
      model.required = remote;
      document.getElementById('cloud-review-note').hidden = !remote;
      model.placeholder = remote ? 'Vision model ID' : 'Profile default';
    }
    function updateStatus() {
      if (!options) return;
      const problems = [];
      if (!options.services.reviewer.ready) problems.push(options.services.reviewer.detail);
      else if (!options.review_models.length && !model.value) problems.push('Install or select a reviewer model');
      if (!options.services.comfyui.ready) problems.push('Start ComfyUI');
      else {
        const backend = field('concept_backend').value || options.defaults.concept_backend;
        const checkpoint = field('checkpoint').value || options.defaults.checkpoint;
        const sdxl = options.checkpoints.includes(checkpoint);
        const available = {
          sdxl, auto: sdxl || options.z_image_turbo_ready || options.qwen_image_2512_ready,
          z_image_turbo: options.z_image_turbo_ready, qwen_image_2512: options.qwen_image_2512_ready,
        };
        if (!picture.files.length && available[backend] === false) problems.push('Install a concept model');
      }
      status.className = 'service-status ' + (problems.length ? 'warning' : 'good');
      status.textContent = problems.length ? problems.join(' ? ') : 'Reviewer and ComfyUI connected';
    }
    async function load() {
      const request = ++revision;
      options = null;
      setHelp(profile, 'profile-help');
      syncModel(['openai', 'anthropic'].includes(provider.value));
      status.textContent = 'Checking services?';
      try {
        const query = new URLSearchParams({profile: profile.value, reviewer: provider.value});
        const response = await fetch('/api/setup/options?' + query, {cache: 'no-store'});
        if (!response.ok) throw new Error('Setup status unavailable');
        const data = await response.json();
        if (request !== revision) return;
        options = data;
        syncModel(data.reviewer_is_cloud);
        Object.entries(data.defaults).forEach(([name, value]) => {
          const control = field(name);
          if (!control) return;
          if (control.tagName === 'SELECT' && control.options[0].value === '') {
            control.options[0].textContent = 'Default ? ' + value;
          } else {
            control.placeholder = 'Default ? ' + value;
          }
        });
        fillDatalist('installed-checkpoints', data.checkpoints);
        fillDatalist('installed-review-models', data.review_models);
        updateStatus();
      } catch (error) {
        if (request !== revision) return;
        status.className = 'service-status warning';
        status.textContent = 'Service status unavailable';
      }
    }

    function syncPicture() {
      brief.required = !picture.files.length;
      updateStatus();
    }
    document.getElementById('copy-parameters').addEventListener('click', () => {
      const editor = field('model_parameters');
      if (options && !editor.value.trim()) editor.value = options.model_parameters;
      editor.focus();
    });
    picture.addEventListener('change', syncPicture);
    use.addEventListener('change', () => setHelp(use, 'use-help'));
    profile.addEventListener('change', load);
    provider.addEventListener('change', () => {
      model.value = '';
      load();
    });
    ['concept_backend', 'checkpoint', 'model'].forEach(name => {
      field(name).addEventListener('input', updateStatus);
    });
    window.addEventListener('focus', load);
    syncPicture();
    setHelp(use, 'use-help');
    load();
  }

  initRunProgress();
  initSetupOptions();
})();
"""


# The System page's checks deliberately wait on services that may not be
# running -- one ComfyUI probe alone carries a 25 s timeout, and the whole
# report was measured at ~5.8 s even when every connection is refused
# instantly. Rendering that synchronously meant the browser sat on a blank
# request the entire time, so the nav link read as a dead button. The page
# now returns its shell immediately and fills itself in from /api/doctor,
# which runs exactly the same checks -- the wait is unchanged, but it is
# visible and the rest of Studio stays usable during it.
DOCTOR_JS = """
(function () {
  function initDoctor() {
    var shell = document.getElementById('doctor-shell');
    if (!shell) return;
    fetch('/api/doctor', { cache: 'no-store' })
      .then(function (response) {
        if (!response.ok) throw new Error('HTTP ' + response.status);
        return response.text();
      })
      .then(function (fragment) { shell.outerHTML = fragment; })
      .catch(function (error) {
        var status = document.getElementById('doctor-status');
        if (!status) return;
        status.className = 'error';
        status.textContent = 'Could not run the system checks (' + error.message + '). Reload to try again.';
      });
  }
  initDoctor();
})();
"""


# Loaded on every page (see _page()), unlike STUDIO_JS which only loads on
# pages that actually need it (a busy run, the New-asset form). This has to
# be global: the whole point is that a run's progress stays one click away
# no matter which page you are looking at, not just its own.
ACTIVE_RUNS_JS = """
(function () {
  function escapeHtml(text) {
    var div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }

  function initActiveRuns() {
    var container = document.getElementById('active-runs');
    if (!container) return;

    function render(runs) {
      container.innerHTML = runs.map(function (run) {
        var label = run.state === 'awaiting_review' ? 'needs you' : run.current_stage;
        return '<a class="active-run-chip ' + run.state + '" href="/run/' + encodeURIComponent(run.run_id) + '">' +
          '<span class=dot></span><span class=title>' + escapeHtml(run.title) + '</span>' +
          '<small>' + escapeHtml(label) + '</small></a>';
      }).join('');
    }

    function installChip(p) {
      if (!p || p.state !== 'running') return '';
      var pct = Math.round(p.fraction * 100);
      var gbDone = (p.done_bytes / 1073741824).toFixed(1), gbAll = (p.total_bytes / 1073741824).toFixed(1);
      return '<a class="active-run-chip running" href="/setup"><span class=dot></span><span class=title>Downloading models</span>' +
        '<small>' + pct + '% · ' + gbDone + '/' + gbAll + ' GB</small></a>';
    }

    function poll() {
      Promise.all([
        fetch('/api/active-runs', { cache: 'no-store' }).then(function (response) { return response.json(); }),
        fetch('/api/setup/progress', { cache: 'no-store' }).then(function (response) { return response.json(); }).catch(function () { return null; })
      ]).then(function (both) {
        render(both[0]);
        container.innerHTML = installChip(both[1]) + container.innerHTML;
        window.setTimeout(poll, 4000);
      }).catch(function () { window.setTimeout(poll, 8000); });
    }

    poll();
  }

  initActiveRuns();
})();
"""


SETUP_JS = r"""
(function () {
  const search = document.getElementById('model-search');
  const role = document.getElementById('model-role');
  function filterModels() {
    const query = search.value.trim().toLowerCase();
    let shown = 0;
    document.querySelectorAll('.model').forEach(row => {
      row.hidden = !row.textContent.toLowerCase().includes(query) || (role.value && role.value !== row.dataset.role);
      if (!row.hidden) shown++;
    });
    document.getElementById('model-no-results').hidden = shown !== 0;
  }
  search.addEventListener('input', filterModels);
  role.addEventListener('change', filterModels);
  var panel = document.getElementById('install-progress');
  if (!panel) return;
  function gb(bytes) { return (bytes / 1073741824).toFixed(1) + ' GB'; }
  function mb(bytes) { return (bytes / 1048576).toFixed(0) + ' MB'; }
  function size(bytes) { return bytes >= 5e8 ? gb(bytes) : mb(bytes); }
  function clock(seconds) {
    if (seconds == null) return 'estimating…';
    var m = Math.floor(seconds / 60), h = Math.floor(m / 60);
    return h ? h + ' h ' + (m % 60) + ' min' : (m ? m + ' min ' + (seconds % 60) + ' s' : seconds + ' s');
  }
  function esc(text) { var d = document.createElement('div'); d.textContent = text; return d.innerHTML; }
  function bar(fraction, label) {
    var pct = Math.round(Math.max(0, Math.min(1, fraction)) * 100);
    return '<div class=bar role=progressbar aria-valuemin=0 aria-valuemax=100 aria-valuenow=' + pct + ' aria-label="' + esc(label) + '"><span style="width:' + pct + '%"></span></div>';
  }
  var boxes = Array.prototype.slice.call(document.querySelectorAll('input[name=models]'));
  var selected = document.getElementById('selected-size');
  function showSelection() {
    var total = boxes.reduce(function (sum, box) { return sum + (box.checked ? Number(box.dataset.bytes || 0) : 0); }, 0);
    if (selected) selected.textContent = total ? 'Selected: ' + size(total) : 'Nothing selected';
  }
  boxes.forEach(function (box) { box.addEventListener('change', showSelection); });
  if (boxes.length) showSelection();
  function render(p) {
    if (p.state === 'idle') { panel.hidden = true; return; }
    panel.hidden = false;
    var head = {running: 'Installing', done: 'Finished', failed: 'Stopped', cancelled: 'Cancelled'}[p.state] || p.state;
    var speed = p.speed_bytes_per_second > 1 ? ' · ' + mb(p.speed_bytes_per_second) + '/s' : '';
    var html = '<h2>' + head + ': ' + size(p.done_bytes) + ' of ' + size(p.total_bytes) + speed +
      (p.state === 'running' ? ' · ' + clock(p.eta_seconds) + ' left' : '') + '</h2>' + bar(p.fraction, 'Overall progress');
    html += '<ul class=files>' + p.files.map(function (f) {
      var fraction = f.size ? f.done / f.size : 0;
      var note = {waiting: 'waiting', downloading: size(f.done) + ' / ' + size(f.size) + (f.speed > 1 ? ' · ' + mb(f.speed) + '/s' : ''),
        verifying: 'verifying checksum…', done: 'verified', skipped: 'already installed', failed: 'failed: ' + esc(f.error)}[f.state] || f.state;
      return '<li><div class=row><strong>' + esc(f.name) + '</strong><span>' + note + '</span></div>' + bar(f.state === 'done' || f.state === 'skipped' ? 1 : fraction, f.name) + '</li>';
    }).join('') + '</ul>';
    if (p.error) html += '<p class=error role=alert>' + esc(p.error) + '</p>';
    html += '<details><summary>Activity log</summary><pre>' + esc(p.log.join('\n')) + '</pre></details>';
    panel.innerHTML = html;
    var cancel = document.getElementById('cancel-install');
    if (cancel) cancel.hidden = p.state !== 'running';
  }
  function poll() {
    fetch('/api/setup/progress', {cache: 'no-store'}).then(function (r) { return r.json(); }).then(function (p) {
      render(p);
      if (p.state === 'done') { window.setTimeout(function () { window.location.reload(); }, 1500); return; }
      window.setTimeout(poll, p.state === 'running' ? 1000 : 4000);
    }).catch(function () { window.setTimeout(poll, 5000); });
  }
  poll();
})();
"""


def _probe(url: str) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return response.status == 200, f"HTTP {response.status}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _json_get(url: str) -> tuple[Any | None, str]:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return json.load(response), f"HTTP {response.status}"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _form(handler: BaseHTTPRequestHandler) -> dict[str, str]:
    try:
        length = int(handler.headers.get("Content-Length", "0"))
    except ValueError as exc:
        handler.close_connection = True
        raise ValueError("the request had no readable length") from exc
    if length < 0 or length > 1_000_000:
        # The body is deliberately not read, so this connection can no longer
        # be trusted to start the next request at a message boundary. Closing
        # it keeps an oversized form from desynchronising a keep-alive
        # connection and corrupting whatever request follows.
        handler.close_connection = True
        raise ValueError("form is too large")
    parsed = parse_qs(handler.rfile.read(length).decode("utf-8"), keep_blank_values=True)
    return {key: values[-1] for key, values in parsed.items()}


def _form_lists(handler: BaseHTTPRequestHandler) -> dict[str, list[str]]:
    """Like _form(), but keeps every value of a repeated field (a group of checkboxes)."""
    try:
        length = int(handler.headers.get("Content-Length", "0"))
    except ValueError as exc:
        handler.close_connection = True
        raise ValueError("the request had no readable length") from exc
    if length < 0 or length > 1_000_000:
        handler.close_connection = True
        raise ValueError("form is too large")
    return parse_qs(handler.rfile.read(length).decode("utf-8"), keep_blank_values=True)


def _multipart_form(
    handler: BaseHTTPRequestHandler, *, max_bytes: int
) -> dict[str, str | tuple[str, bytes]]:
    """Parse one multipart/form-data POST body, the one request shape _form()
    cannot handle because it is not urlencoded.

    Built on the standard library's own MIME parser (email.message_from_bytes)
    rather than a hand-rolled boundary splitter or the deprecated cgi module:
    this is security-relevant request parsing, so correctness on malformed or
    adversarial input matters more than brevity. A plain field comes back as
    its decoded string value; a file field comes back as (filename, bytes).
    """
    content_type = handler.headers.get("Content-Type", "")
    if not content_type.startswith("multipart/form-data"):
        raise ValueError("expected a multipart/form-data request")
    try:
        length = int(handler.headers.get("Content-Length", "0"))
    except ValueError as exc:
        handler.close_connection = True
        raise ValueError("the request had no readable length") from exc
    if length < 0 or length > max_bytes:
        # Same reasoning as _form()'s cap: do not read an oversized body,
        # and do not trust this connection for a further request afterward.
        handler.close_connection = True
        raise ValueError("upload is too large")
    body = handler.rfile.read(length)
    message = email.message_from_bytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body
    )
    if not message.is_multipart():
        raise ValueError("malformed multipart request")
    result: dict[str, str | tuple[str, bytes]] = {}
    for part in message.get_payload():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        result[name] = (filename, payload) if filename is not None else payload.decode("utf-8", "replace")
    return result


def _slug() -> str:
    from datetime import datetime, timezone

    return "asset-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:5]


def _artifact_url(run_id: str, relative_path: str) -> str:
    return f"/artifact/{quote(run_id)}/{quote(relative_path, safe='/')}"


def _stage_url(run_id: str, stage_id: str) -> str:
    return f"/run/{quote(run_id)}/stage/{quote(stage_id)}"


def _run_progress(run) -> float:
    """Normalized progress across stages that apply to this asset.

    A stage's own fractional progress counts while it is running, instead of
    making the dashboard look frozen until a whole stage settles. D0 is the
    only stage that can change applicability; excluded stages are therefore
    omitted once the compiled contract identifies them.
    """
    applicable = [stage for stage in run.stages if stage.applicable]
    if not applicable:
        return 0.0
    return sum(stage.progress for stage in applicable) / len(applicable)


def _progress_bar(
    value: float,
    *,
    label: str,
    bar_id: str | None = None,
    extra_class: str = "",
) -> str:
    percent = round(max(0.0, min(1.0, value)) * 100)
    identifier = f' id="{html.escape(bar_id)}"' if bar_id else ""
    return (
        f'<div class="bar overall {html.escape(extra_class)}" role="progressbar" aria-label="{html.escape(label)}" '
        f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percent}">'
        f'<span{identifier} style="width:{percent}%"></span></div>'
    )


def _timeline(run, *, active: str | None = None, mark_progress_id: bool = False) -> str:
    """Every stage as a link to its own detail page.

    The timeline used to be inert, which meant an approved stage's evidence
    became unreachable in the browser the moment the run moved past it --
    the run page only ever renders the *current* stage.

    `mark_progress_id` gives the active tile's bar a stable id so STUDIO_JS
    can update its width without a full page reload. Only the run page (where
    `active` really is the run's live current_stage) passes it; the stage
    detail page's `active` is just whichever stage the human is looking at.
    """
    tiles = []
    for item in run.stages:
        classes = "stage " + item.state + (" active" if item.stage_id == active else "")
        if item.applicable:
            state_badge = f'<span class="badge">{html.escape(item.state.replace("_", " "))}</span>'
        else:
            state_badge = '<span class="badge na">not applicable</span>'
        gate = '<span class="badge gate">human gate</span>' if item.gate_required else ""
        bar_id = ' id="active-stage-bar"' if mark_progress_id and item.stage_id == active else ""
        percent = round(item.progress * 100)
        tiles.append(
            f'<a class="{classes}" href="{_stage_url(run.run_id, item.stage_id)}">'
            f"<strong>{item.stage_id}</strong><small>{html.escape(item.label)}</small>"
            f'{state_badge}{gate}<div class="bar" role="progressbar" aria-label="{html.escape(item.stage_id)} progress" '
            f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percent}">'
            f'<span{bar_id} style="width:{percent}%"></span></div></a>'
        )
    columns = max(len(run.stages), 1)
    return (
        f'<div class="timeline" style="grid-template-columns:repeat({columns},minmax(88px,1fr))">'
        + "".join(tiles)
        + "</div>"
    )


def _spec(run) -> str:
    if run.spec is None:
        return '<p class="muted">The asset specification is pending.</p>'
    equipment = "".join(
        "<li>"
        f"<strong>{html.escape(item.equipment_id)}</strong> — {html.escape(item.category)}, "
        f"{html.escape(item.side)}, <code>{html.escape(item.socket)}</code>, {html.escape(item.grip)}"
        "</li>"
        for item in run.spec.equipment
    )
    components = "".join(
        "<li>"
        f"<strong>{html.escape(item.component_id)}</strong> — {html.escape(item.role)}, "
        f"{html.escape(item.motion)} via {html.escape(item.connection)}"
        "</li>"
        for item in run.spec.components
    )
    anatomy = html.escape(run.spec.anatomy_family or "not applicable")
    height = f"{run.spec.height_m:.2f} m high" if run.spec.height_m is not None else "height not applicable"
    dimensions = " × ".join(f"{item:g}" for item in run.spec.dimensions_m) + " m"
    return (
        f"<p>{html.escape(run.spec.creative_direction)}</p>"
        f"<p><span class=badge>{html.escape(run.spec.asset_kind)}</span> "
        f"<span class=badge>{html.escape(run.spec.behavior)}</span> "
        f"<span class=badge>{anatomy}</span> <span class=badge>{height}</span> "
        f"<span class=badge>{dimensions}</span></p>"
        f"<h3>Component contract</h3><ul>{components or '<li>Single continuous asset</li>'}</ul>"
        f"<h3>Equipment contract</h3><ul>{equipment or '<li>None</li>'}</ul>"
        f"<h3>Animations / states</h3><p>{html.escape(', '.join(run.spec.animations) or 'Static')}</p>"
        f"<h3>Locked features</h3><ul>{''.join(f'<li>{html.escape(x)}</li>' for x in run.spec.locked_features)}</ul>"
    )


def _qwen_review(stage) -> str:
    if not stage.qwen_reviews:
        return '<p class="muted">No AI review yet.</p>'
    return _one_qwen_review(stage.qwen_reviews[-1])


def _one_qwen_review(review) -> str:
    return (
        '<div class="review">'
        f"<p>{html.escape(review.summary)}</p>"
        f"<p><span class=badge>confidence {review.confidence:.0%}</span> "
        f"<span class=badge>locked requirements {'pass' if review.hard_requirements_satisfied else 'fail'}</span> "
        f"<span class='badge recommended'>recommended {html.escape(review.recommended_evidence_id or 'none')}</span></p>"
        f"<h3>Strengths</h3><ul>{''.join(f'<li>{html.escape(x)}</li>' for x in review.strengths) or '<li>None recorded</li>'}</ul>"
        f"<h3>Issues</h3><ul>{''.join(f'<li>{html.escape(x)}</li>' for x in review.issues) or '<li>None recorded</li>'}</ul>"
        f"<h3>If rejected</h3><ul>{''.join(f'<li>{html.escape(x)}</li>' for x in review.recommended_changes) or '<li>Use the human comment.</li>'}</ul>"
        "</div>"
    )


# Metrics every evidence card carries for bookkeeping rather than for the
# reader; they are still in the full JSON, just not worth a badge each.
_ROUTINE_METRICS = frozenset({"iteration", "selectable", "role"})


def _metric_badges(metrics: dict) -> str:
    """Read a few scalar metrics at a glance. Keep full precision in the record."""
    interesting = [
        (key, value)
        for key, value in metrics.items()
        if key not in _ROUTINE_METRICS and type(value) in (int, float, bool)
    ]
    if not interesting:
        return ""
    shown = []
    for key, value in interesting[:4]:
        if type(value) is bool:
            display = "yes" if value else "no"
        elif type(value) is int:
            display = f"{value:,}"
        else:
            display = f"{value:,.2f}".rstrip("0").rstrip(".")
            if display in {"0", "-0"} and value:
                display = "<0.01" if value > 0 else ">−0.01"
        shown.append(f'<span class=badge>{html.escape(key.replace("_", " "))} · {html.escape(display)}</span>')
    return f'<p class="metrics">{"".join(shown)}</p>'


def _evidence_iteration(item, stage) -> int:
    """Which attempt produced this artefact.

    Evidence written without an explicit iteration belongs to the attempt in
    progress -- the same rule the flat renderer used when it decided whether
    an item was still selectable.
    """
    raw = item.metrics.get("iteration")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return stage.iteration
    return int(raw)


def _model_preview(url: str, label: str, poster: str = "") -> str:
    alt = html.escape(label, quote=True)
    poster_attr = f' poster="{poster}"' if poster else ""
    return (
        f'<model-viewer class=glb-preview src="{url}" alt="{alt}"{poster_attr} '
        'loading=lazy camera-controls touch-action=pan-y shadow-intensity="0.55" '
        'camera-orbit="30deg 68deg 90%" interaction-prompt=none aria-label="Interactive 3D preview"></model-viewer>'
        '<p class=viewer-note>Drag to rotate · Scroll or pinch to zoom</p>'
    )


def _evidence(run, stage, *, allow_selection: bool = True) -> tuple[str, list[str]]:
    """One stage's evidence, grouped by attempt, newest attempt first.

    A gate that has been rejected and retried a few times accumulates every
    attempt's artefacts on the same stage. Rendered as one flat grid, the two
    candidates actually up for decision were indistinguishable from eight
    superseded ones, and only the radio buttons hinted at which was which.
    """
    recommended = stage.qwen_reviews[-1].recommended_evidence_id if stage.qwen_reviews else None
    if stage.metrics.get("qwen_goal_satisfied") is False:
        recommended = None
    groups: dict[int, list] = {}
    for item in stage.evidence:
        groups.setdefault(_evidence_iteration(item, stage), []).append(item)
    if not groups:
        return "", []

    choices: list[str] = []
    sections: list[str] = []
    for iteration in sorted(groups, reverse=True):
        current = iteration == stage.iteration
        cards = []
        supporting_cards = []
        has_model = False
        for item in groups[iteration]:
            url = _artifact_url(run.run_id, item.relative_path)
            pick = (
                '<span class="badge recommended">AI pick</span>'
                if item.evidence_id == recommended
                else ""
            )
            details = (
                '<details class="inspection-drawer"><summary>Technical evidence details</summary>'
                f"<pre>{html.escape(json.dumps({**item.metrics, 'sha256': item.sha256}, indent=2))}</pre></details>"
            )
            if item.media_type.startswith("image/"):
                choice = ""
                if (
                    allow_selection
                    and current
                    and item.metrics.get("selectable") is True
                    and stage.state == "awaiting_review"
                ):
                    choice = (
                        f'<label class=evidence-select><input form=human-decision type=radio name=selected_evidence_id '
                        f'value="{html.escape(item.evidence_id, quote=True)}"'
                        f'{" required" if stage.stage_id == "D1" else ""}>'
                        f"Use {html.escape(item.label)}</label>"
                    )
                    choices.append(choice)
                body = (
                    f'<a href="{url}" target=_blank><img loading=lazy src="{url}" '
                    f'alt="{html.escape(item.label)}"></a>'
                )
            elif item.media_type in {"model/gltf-binary", "model/gltf+json"} or item.relative_path.lower().endswith(".glb"):
                choice = ""
                body = f'<a class="button secondary" href="{url}" download>Download GLB</a>'
                if current and not has_model:
                    body = _model_preview(url, item.label) + body
                    has_model = True
            else:
                choice = ""
                body = f'<a class="button secondary" href="{url}" target=_blank>View file</a>'
            primary = bool(choice) or (
                stage.stage_id != "D1"
                and (item.media_type.startswith(("image/", "model/")) or item.relative_path.lower().endswith(".glb"))
            )
            card = (
                '<section class="card evidence is-candidate">'
                f'<h3>{html.escape(item.label)} {pick}</h3>{body}{choice}'
                f'{_metric_badges(item.metrics) if not allow_selection else ""}{details}</section>'
            )
            if not allow_selection or primary:
                cards.append(card)
            else:
                supporting_cards.append(card)
        section = '<div class="evidence-grid">' + "".join(cards) + "</div>" if cards else ""
        if supporting_cards:
            section += ('<details class="card inspection-drawer"><summary>Stage files</summary>'
                        '<div class="evidence-grid">' + "".join(supporting_cards) + '</div></details>')
        if not current:
            section = f'<details class="card"><summary>Previous version {iteration}</summary>{section}</details>'
        sections.append(section)
    return "".join(sections), choices


def _decision_history(stage) -> str:
    """The append-only human record for one stage.

    Gate decisions are the product's core claim, and until now they were
    only visible as raw JSON inside the last thirty run events -- which a
    long run pushes out entirely.
    """
    if not stage.human_decisions:
        return '<p class="muted">No human decision has been recorded at this gate yet.</p>'
    rows = []
    for item in stage.human_decisions:
        facts = [f"<span class=badge>{len(item.evidence_hashes)} artefacts hash-bound</span>"]
        if item.selected_evidence_id:
            facts.append(f"<span class=badge>selected {html.escape(item.selected_evidence_id)}</span>")
        if item.target_stage_id:
            facts.append(f"<span class=badge>target {html.escape(item.target_stage_id)}</span>")
        if item.overrides:
            facts.append(f"<span class=badge>overrides {html.escape(json.dumps(item.overrides))}</span>")
        if item.assisted_by_review_id:
            facts.append(
                f"<span class='badge recommended'>AI-assisted {html.escape(item.assisted_by_review_id)}</span>"
            )
        if item.actor == "agent":
            facts.append("<span class='badge recommended'>Decided by an AI agent over MCP</span>")
        elif item.actor == "ai_judge":
            confidence = f" · {item.judge_confidence:.0%} confidence" if item.judge_confidence is not None else ""
            facts.append(
                f"<span class='badge recommended'>Decided by the AI judge{html.escape(confidence)}"
                f" · autonomy {item.autonomy_level or '?'}</span>"
            )
            if item.needs_attention:
                facts.append("<span class='badge needs'>needs attention</span>")
        rows.append(
            f'<li class="{html.escape(item.decision)}"><strong>{html.escape(item.decision)}</strong> '
            f'<span class=muted>{html.escape(item.created_at.isoformat())}</span>'
            f"<p>{html.escape(item.comment) or '<span class=muted>No comment recorded.</span>'}</p>"
            f'<p class="metrics">{"".join(facts)}</p></li>'
        )
    return f'<ul class="decisions">{"".join(rows)}</ul>'


def _ai_recommendation_form(run, stage, csrf: str) -> str:
    """Render a review recommendation as an explicit human confirmation.

    The model never submits the gate. The review ID is posted only by this
    dedicated confirmation form, so an ordinary manual decision is not
    mislabeled as AI-assisted.
    """
    if stage.state != "awaiting_review" or not stage.qwen_reviews:
        return ""
    review = stage.qwen_reviews[-1]
    if review.stage_id != stage.stage_id or review.iteration != stage.iteration:
        return ""
    if stage.stage_id == "D10":
        return (
            '<details class=decision-more><summary>AI review notes</summary>'
            f'<p>{html.escape(review.summary)}</p></details>'
        )
    if stage.stage_id in {"D2", "D3"} and "qwen_goal_satisfied" not in stage.metrics:
        return ""
    recommended_item = next(
        (
            item
            for item in stage.evidence
            if item.evidence_id == review.recommended_evidence_id
            and item.metrics.get("selectable") is True
        ),
        None,
    )
    decision = (
        "approve"
        if (review.hard_requirements_satisfied and recommended_item is not None
            and stage.metrics.get("qwen_goal_satisfied") is not False)
        else "reject"
    )
    selected_input = (
        f'<input type=hidden name=selected_evidence_id value="{html.escape(recommended_item.evidence_id, quote=True)}">'
        if recommended_item is not None
        else ""
    )
    details = review.recommended_changes or review.issues
    comment = review.summary
    if details:
        comment += " Suggested changes: " + "; ".join(details)
    verdict = "Accept AI pick" if decision == "approve" else "Request the suggested revision"
    suggestion = recommended_item.label if decision == "approve" else "Revision suggested"
    advance_hint = '<p class=muted>Approves and advances in one step.</p>' if decision == "approve" else ""
    return (
        '<details class="decision-more"><summary>AI suggestion</summary>'
        f'<p><strong>{html.escape(suggestion)}</strong></p>'
        f'<p>{html.escape(review.summary)}</p>{advance_hint}'
        f'<form method=post action="/run/{html.escape(run.run_id, quote=True)}/decision">'
        f'<input type=hidden name=csrf value="{html.escape(csrf, quote=True)}">'
        f'<input type=hidden name=stage_id value="{html.escape(stage.stage_id, quote=True)}">'
        f'<input type=hidden name=decision value="{decision}">'
        f'<input type=hidden name=comment value="{html.escape(comment, quote=True)}">'
        f'<input type=hidden name=assisted_by_review_id value="{html.escape(review.review_id, quote=True)}">'
        f'{selected_input}<button class=secondary type=submit>{html.escape(verdict)}</button>'
        '</form></details>'
    )


def _decision_form(run, stage, csrf: str, choices: list[str]) -> str:
    """Focused human gate with infrequent controls behind progressive disclosure."""
    if stage.state != "awaiting_review":
        return ""
    stage_index = next(
        (index for index, item in enumerate(run.stages) if item.stage_id == stage.stage_id),
        0,
    )
    rollback_targets = [
        item
        for item in run.stages[:stage_index]
        if item.applicable and item.state in {"approved", "skipped", "rejected", "failed"}
    ]
    rollback_options = "".join(
        f'<option value="{html.escape(item.stage_id, quote=True)}">'
        f'{html.escape(item.stage_id)}: {html.escape(item.label)}</option>'
        for item in rollback_targets
    )
    rollback_block = (
        '<label for=rollback-target>Roll back to</label>'
        f'<select id=rollback-target name=target_stage_id>'
        f'<option value="">Choose an earlier stage</option>{rollback_options}</select>'
        if rollback_targets
        else '<input type=hidden name=target_stage_id value="">'
    )
    rollback_button = (
        '<button class=danger name=decision value=rollback type=submit formnovalidate>Roll back</button>'
        if rollback_targets
        else ""
    )
    approve_label = {
        "D1": "Use selected concept", "D2": "Approve mesh and continue",
        "D3": "Approve cleanup and continue", "D10": "Approve final asset",
    }.get(stage.stage_id, "Approve and continue")
    if stage.stage_id == "D10":
        decision_url = f"/run/{html.escape(run.run_id, quote=True)}/decision"
        fields = f'<input type=hidden name=csrf value="{html.escape(csrf, quote=True)}"><input type=hidden name=stage_id value=D10>'
        revisions = (
            '<details class=decision-more><summary>Request a revision</summary>'
            f'<form method=post action="{decision_url}">{fields}'
            '<label for=revision-stage>Stage to revise</label>'
            '<select id=revision-stage name=target_stage_id required>'
            f'<option value="">Choose a stage</option>{rollback_options}</select>'
            '<label for=decision-comment>What should change?</label>'
            '<textarea id=decision-comment name=comment maxlength=1000 required></textarea>'
            '<p class=field-hint>Dependent stages will rebuild too.</p>'
            '<button class=secondary name=decision value=rollback type=submit>Return for revision</button></form></details>'
            if rollback_targets else ""
        )
        return (
            '<section class=card><h2>Final review</h2><p>Rotate the model and check the finish before approving.</p>'
            f'<form id=human-decision method=post action="{decision_url}">{fields}'
            f'<button class=primary name=decision value=approve type=submit>{approve_label}</button></form>'
            f'{revisions}{_ai_recommendation_form(run, stage, csrf)}</section>'
        )
    direction = ("Select an image to use as the concept." if stage.stage_id == "D1" and choices
                 else "Approve this result to start the next stage.")
    return (
        f'<section class=card><h2>Review</h2><p>{direction}</p>'
        f'<form id=human-decision method=post action="/run/{html.escape(run.run_id, quote=True)}/decision">'
        f'<input type=hidden name=csrf value="{html.escape(csrf, quote=True)}">'
        f'<input type=hidden name=stage_id value="{html.escape(stage.stage_id, quote=True)}">'
        + f'<button class=primary name=decision value=approve type=submit>{approve_label}</button>'
        '<details class=decision-more><summary>Request a revision</summary>'
        '<label for=decision-comment>What should change? (required)</label>'
        '<textarea id=decision-comment name=comment placeholder="For example, keep the handle separate from the lid"></textarea>'
        '<button class=secondary name=decision value=reject type=submit formnovalidate>Request revision</button>'
        '<details><summary>Technical controls</summary>'
        '<label for=decision-overrides>Technical overrides (JSON, optional)</label>'
        "<textarea id=decision-overrides name=overrides placeholder='For example: {&quot;seed&quot;: 42}'></textarea>"
        + rollback_block
        + '<div class=actions><button class=secondary name=decision value=retry type=submit formnovalidate>'
        'Retry unchanged</button><button class=secondary name=decision value=edit type=submit formnovalidate>'
        'Edit inputs and retry</button>'
        + ('<button class=secondary name=decision value=skip type=submit formnovalidate>Mark not applicable</button>'
           if stage.stage_id != "D10" else "")
        + rollback_button
        + f'</div></details></details></form>{_ai_recommendation_form(run, stage, csrf)}</section>'
    )


def _manual_qwen_image_form(run, stage, csrf: str, *, busy: bool) -> str:
    """Offer a direct D1 candidate without bypassing the stored production contract."""
    if stage.stage_id != "D1":
        return ""
    if busy or stage.state != "awaiting_review":
        return (
            '<section class="card console"><h2>Direct Qwen Image 2512 render</h2>'
            '<p class=muted>A direct prompt is available when this concept gate is waiting for review. '
            'Use the controls below to monitor or stop a running job.</p></section>'
        )
    return (
        '<section class="card console"><div class=console-head><div><h2>Direct Qwen Image 2512 render</h2>'
        '</div></div><p>Try a prompt for one more concept.</p>'
        f'<form method=post action="/run/{html.escape(run.run_id)}/qwen-image">'
        f'<input type=hidden name=csrf value="{csrf}">'
        '<label for=direct-prompt>Visual prompt</label><textarea id=direct-prompt name=prompt minlength=12 required '
        'placeholder="Example: hand-painted clockwork courier with a canvas satchel on its left side and a brass lantern in its right hand; neutral studio background, clear proportions."></textarea>'
        '<label for=direct-seed>Optional deterministic seed</label><input id=direct-seed type=number name=seed min=0 step=1 placeholder="Leave blank for a fresh random seed">'
        '<div class=prompt-tools><button class=primary type=submit>Generate concept</button>'
        '<button class=secondary type=reset>Clear</button></div></form></section>'
    )


def _upload_image_form(run, stage, csrf: str, *, busy: bool) -> str:
    """Offer an uploaded image as a D1 candidate, through the same gate as any other."""
    if stage.stage_id != "D1":
        return ""
    if busy or stage.state != "awaiting_review":
        return (
            '<section class="card console"><h2>Upload your own concept image</h2>'
            '<p class=muted>An upload is available when this concept gate is waiting for review.</p></section>'
        )
    return (
        '<section class="card console"><div class=console-head><div><h2>Upload your own concept image</h2>'
        '<p class=muted>Skip generation and supply the D1 candidate yourself.</p></div>'
        '<span class="badge recommended">ready</span></div>'
        '<p>Use art you already have instead of generating a new candidate. It goes through the same '
        f'isolation and quality gate every generated concept does{_hint("Studio isolates the subject by flood-filling a mostly green, edge-connected background inward from the border -- the same check every generated concept passes. An image on a plain white, textured, or busy background will likely fail it; the fastest fix is compositing your art onto a flat green backdrop before uploading.")} '
        '-- render or place your subject on a clean, mostly green background before uploading.</p>'
        f'<form method=post action="/run/{html.escape(run.run_id)}/upload-image" enctype=multipart/form-data>'
        f'<input type=hidden name=csrf value="{csrf}">'
        '<label for=concept-upload>Image file</label><input id=concept-upload type=file name=image accept="image/*" required>'
        '<div class=prompt-tools><button class=primary type=submit>Upload as a candidate</button></div>'
        '</form></section>'
    )


def _studio_controls(run, stage, coordinator: StudioCoordinator, csrf: str, *, busy: bool) -> str:
    stopping = coordinator.stopping(run.run_id)
    if stopping:
        status = "Stop requested. Waiting for the active worker to reach a safe stop point."
        status_class = "stopping"
    elif busy:
        status = f"Running {stage.stage_id} at {stage.progress:.0%}. This page updates automatically."
        status_class = ""
    else:
        status = "Idle. You can render, review, resume a blocked stage, or free ComfyUI model memory."
        status_class = "idle"
    stop_action = (
        f'<form method=post action="/run/{html.escape(run.run_id)}/stop"><input type=hidden name=csrf value="{csrf}">'
        '<button class=danger type=submit>Stop current Studio work</button></form>'
        if busy and not stopping
        else '<button class=danger type=button disabled>No active Studio job</button>'
    )
    memory_action = (
        f'<form method=post action="/run/{html.escape(run.run_id)}/gpu-free"><input type=hidden name=csrf value="{csrf}">'
        '<button class=memory type=submit>Unload ComfyUI models + free VRAM</button></form>'
        if not busy
        else '<button class=memory type=button disabled>Free VRAM after the job stops</button>'
    )
    archive_action = (
        f'<form method=post action="/run/{html.escape(run.run_id)}/unarchive">'
        f'<input type=hidden name=csrf value="{csrf}">'
        '<button class=secondary type=submit>Unarchive this run</button></form>'
        if run.archived
        else f'<form method=post action="/run/{html.escape(run.run_id)}/archive">'
        f'<input type=hidden name=csrf value="{csrf}">'
        '<button class=secondary type=submit>Archive this run</button></form>'
    )
    return (
        '<section class="card console"><div class=console-head><div><h2>Studio control console</h2>'
        '<p class=muted>Controls apply only to the local Text2Model Forge Studio job and local ComfyUI service.</p></div>'
        f'<span class=badge>{"stopping" if stopping else "running" if busy else "idle"}</span></div>'
        f'<div id=status-line class="status-line {status_class}">{html.escape(status)}</div>'
        '<div class=control-grid><section class=control-action><h3>Current work</h3>'
        '<p>Interrupts the tracked ComfyUI workflow and preserves all prior evidence. Resume is always explicit.</p>'
        f'{stop_action}</section><section class=control-action><h3>GPU / model memory</h3>'
        '<p>Unloads ComfyUI models and releases its execution cache. The next render will take longer while models reload.</p>'
        f'{memory_action}</section><section class=control-action><h3>Prompt workspace</h3>'
        '<p>The direct-render form includes a local Clear prompt and seed button. It never deletes stored evidence.</p>'
        '<p class=muted>ComfyUI is a shared local service: avoid unrelated Comfy jobs while stopping a Studio render.</p>'
        '</section><section class=control-action><h3>Dashboard visibility</h3>'
        '<p>Hides this run from the default dashboard list. Never deletes anything and is always reversible; '
        'the run stays reachable at its own URL either way.</p>'
        f'{archive_action}</section></div></section>'
    )


# Substrings that show up in an unmet-dependency error: a missing Blender
# executable, an absent config.local.toml worker binding, a ComfyUI model
# that was never installed. Heuristic, not exhaustive -- worst case a real
# bug's error just doesn't get the extra link, which is what happened for
# every failure before this existed.
#
# "urlopen error" is the one addition worth calling out: every network
# reachability check in this codebase goes through urllib, and URLError's
# own __str__ always renders as "<urlopen error ...>" regardless of the
# underlying OS message -- a Linux "Connection refused", a Windows
# "[WinError 10061] ... actively refused it", or a plain socket timeout.
# Matching that wrapper catches all of them at the source instead of
# enumerating each platform's wording one at a time.
_DEPENDENCY_ERROR_HINTS = (
    "not installed",
    "is required",
    "does not exist",
    "config.local.toml",
    "worker binding",
    "executable",
    "not reachable",
    "connection refused",
    "urlopen error",
    "actively refused",
)


_LEGACY_RECOVERY_ERRORS = {
    "Studio stopped between stages; resume is safe.",
    "The local Studio process stopped before this automatic stage completed.",
}


def _stage_message(stage) -> str:
    if stage.error in _LEGACY_RECOVERY_ERRORS:
        return "Check other Studio instances and external workers before resuming from saved state."
    return stage.message


def _error_block(stage) -> str:
    """A failed/blocked stage's raw error, plus what a human can actually do
    about it. Previously this was a bare <pre> of the exception text with no
    guidance beyond the Resume button already shown elsewhere on the page --
    fine for "the render itself failed," unhelpful for "ComfyUI was never
    started," which reads identically to a human until they already know to
    check /doctor."""
    if not stage.error:
        return ""
    if stage.error in _LEGACY_RECOVERY_ERRORS:
        return '<pre class=error>Studio previously marked this run interrupted.</pre>'
    hint = ""
    lowered = stage.error.lower()
    if any(needle in lowered for needle in _DEPENDENCY_ERROR_HINTS):
        hint = (
            '<p class=muted>This looks like a missing local dependency or configuration, not a bad '
            'result. Check <a href="/doctor">the system page</a> for what is and is not reachable, fix '
            "it, then use Resume below to retry this stage from its saved inputs -- no evidence is lost."
            "</p>"
        )
    return f'<pre class=error>{html.escape(stage.error)}</pre>{hint}'


def _duration_badge(stage) -> str:
    """started_at/finished_at are written on every stage transition -- eleven
    call sites in studio_pipeline.py -- but nothing ever read them back; no
    duration was reachable anywhere in the browser. Render what's available:
    a finished duration, an in-progress elapsed time, or neither."""
    if stage.started_at is None:
        return ""
    if stage.finished_at is not None:
        seconds = (stage.finished_at - stage.started_at).total_seconds()
        label = "stage ran <1s" if seconds < 1 else f"stage ran {seconds:.0f}s"
    elif stage.state == "running":
        seconds = (utc_now() - stage.started_at).total_seconds()
        label = f"running {seconds:.0f}s"
    else:
        return f'<span class=badge>started {html.escape(stage.started_at.isoformat(timespec="seconds"))}</span>'
    return f"<span class=badge>{html.escape(label)}</span>"


def _stage_page(store: StudioStore, run_id: str, stage_id: str) -> str:
    """One stage's full record, reachable at any time from the timeline.

    The run page shows only the current stage, so before this every earlier
    stage's evidence, AI reviews, and human decisions were unreachable from
    the browser as soon as the run advanced past them.
    """
    run = store.load(run_id)
    try:
        stage = run.stage(stage_id)
    except KeyError as exc:
        raise FileNotFoundError(f"unknown stage: {stage_id}") from exc
    evidence, _ = _evidence(run, stage, allow_selection=False)
    reviews = (
        "".join(
            f"<h3>Attempt {review.iteration} — {html.escape(review.review_id)}</h3>"
            + _one_qwen_review(review)
            for review in reversed(stage.qwen_reviews)
        )
        or '<p class="muted">No AI review recorded.</p>'
    )
    gate = "Stops for your decision" if stage.gate_required else "Runs automatically"
    error = _error_block(stage)
    original_request = (
        f'<section class="card"><h2>Original request</h2><p>{html.escape(run.description)}</p></section>'
        if stage.stage_id == "D0" else ""
    )
    live = (
        f'<p><a class="button primary" href="/run/{quote(run_id)}">This stage is waiting for your '
        "decision — open the review gate</a></p>"
        if stage.state == "awaiting_review" and run.current_stage == stage.stage_id
        else ""
    )
    return (
        f'<div class=crumb><a href="/">Runs</a><span class=muted>/</span>'
        f'<a href="/run/{quote(run_id)}">{html.escape(run.title)}</a>'
        f'<span class=muted>/</span><span>{html.escape(stage.stage_id)}</span></div>'
        '<section class="card hero">'
        f"<h1>{html.escape(stage.stage_id)} — {html.escape(stage.label)}</h1>"
        f'<p><span class=badge>{html.escape(stage.state.replace("_", " "))}</span> '
        f"<span class=badge>{html.escape(gate)}</span> "
        f"<span class=badge>attempt {stage.iteration}</span> "
        f'<span class=badge>{"applies to this asset" if stage.applicable else "not applicable"}</span> '
        f"{_duration_badge(stage)}</p>"
        f'<div class=progress-label><span>Stage progress</span><span>{stage.progress:.0%}</span></div>'
        f'{_progress_bar(stage.progress, label=f"{stage.stage_id} progress")} '
        f"<p>{html.escape(_stage_message(stage))}</p>{error}{live}"
        f"{_timeline(run, active=stage.stage_id)}</section>"
        f'{original_request}<div class=grid style="margin-top:16px">'
        f'<section class=card><h2>Human decisions</h2>{_decision_history(stage)}</section>'
        '<section class=card><h2>Stage metrics</h2>'
        f'<pre>{html.escape(json.dumps(stage.metrics, indent=2, default=str))}</pre></section></div>'
        f'<section class="card" style="margin-top:16px"><h2>AI reviews</h2>{reviews}</section>'
        f"<h2 style='margin-top:22px'>Evidence</h2>{evidence}"
    )


_USER_PHASES = (
    ("Brief", ("D0",)),
    ("Concept", ("D1",)),
    ("Geometry", ("D2", "D3")),
    ("Structure", ("D4", "D5", "D6", "D7")),
    ("Surface", ("D8", "D9")),
    ("Validate", ("D10",)),
)


def _phase_rail(run, active_stage_id: str) -> str:
    rows = []
    for number, (label, stage_ids) in enumerate(_USER_PHASES, start=1):
        phase_stages = [item for item in run.stages if item.stage_id in stage_ids]
        applicable = [item for item in phase_stages if item.applicable]
        is_active = active_stage_id in stage_ids
        if any(item.state == "awaiting_review" for item in applicable):
            state = "awaiting_review"
            state_text = "Needs review"
        elif any(item.state in {"failed", "blocked", "rejected"} for item in applicable):
            state = "failed"
            state_text = "Stopped"
        elif applicable and all(item.state in {"approved", "skipped"} for item in applicable):
            state = "approved"
            state_text = "Complete"
        elif any(item.state in {"running", "queued"} for item in applicable):
            state = "running"
            state_text = "In progress"
        elif not applicable:
            state = "skipped"
            state_text = "Not needed"
        else:
            state = "pending"
            state_text = "Upcoming"
        target = next(
            (item for item in reversed(phase_stages) if item.applicable),
            phase_stages[0],
        )
        href = (
            f"/run/{quote(run.run_id)}"
            if is_active
            else _stage_url(run.run_id, target.stage_id)
        )
        classes = f"phase-link {state}" + (" active" if is_active else "")
        rows.append(
            f'<a class="{classes}" href="{href}"><span class=phase-dot>{number}</span>'
            f'<span><strong>{html.escape(label)}</strong><small>{html.escape(state_text)}</small></span></a>'
        )
    return (
        '<section class=card><p class=eyebrow>Workflow</p>'
        f'<nav class=phase-list aria-label="Project phases">{"".join(rows)}</nav></section>'
    )


def _completion_panel(run) -> str:
    final_stage = run.stage("D10")
    models = [
        item
        for item in final_stage.evidence
        if item.media_type in {"model/gltf-binary", "model/gltf+json"}
        or item.relative_path.lower().endswith(".glb")
    ]
    final_model = models[-1] if models else None
    final_board = next((item for item in reversed(final_stage.evidence)
                        if item.metrics.get("role") == "final_runtime_board"
                        and item.media_type.startswith("image/")), None)
    board_url = _artifact_url(run.run_id, final_board.relative_path) if final_board else ""
    renders = (
        f'<a class="button secondary" href="{board_url}" target=_blank>Final renders</a>' if board_url else ""
    )
    if final_model:
        url = _artifact_url(run.run_id, final_model.relative_path)
        preview = _model_preview(url, final_model.label, board_url)
        download_label = "Download final GLB" if run.state == "completed" else "Download candidate GLB"
        download = f'<a class="button primary" href="{url}" download>{download_label}</a>'
    else:
        preview = (
            f'<img class=delivery-board src="{board_url}" alt="Final renders">'
            if board_url else '<p class=muted>No final preview is available.</p>'
        )
        download = ""
    if run.state == "completed":
        _, heading, note = _completion_words(run)
        note = f'<p class=muted>{note}</p>' if note else ""
        concept_stage = run.stage("D1")
        approved = next((decision for decision in reversed(concept_stage.human_decisions)
                         if decision.decision == "approve"), None)
        selected = next((item for item in concept_stage.evidence
                         if approved and item.evidence_id == approved.selected_evidence_id
                         and item.media_type.startswith("image/")), None)
        concept = (
            '<details class="inspection-drawer delivery-concept"><summary>Selected concept</summary>'
            f'<img loading=lazy src="{_artifact_url(run.run_id, selected.relative_path)}" alt="Approved concept"></details>'
            if selected else ""
        )
    else:
        heading, note, concept = "Final model", "", ""
    report = f'<a class="button secondary" href="/run/{html.escape(run.run_id, quote=True)}/report">Run report</a>'
    return (
        f'<section class="card completion"><div class=delivery-head><h2>{heading}</h2>{download}</div>'
        f'{note}{_unmet_checks(run)}{preview}<div class=hero-actions>{renders}{report}</div>{concept}</section>'
    )


def _unmet_checks(run) -> str:
    """Why a flagged stage did not pass, in the words of the check that failed. "Needs attention at D10" alone left the
    person to open the report and guess."""
    from .autonomy import release_status

    items = []
    for stage_id in release_status(run)["needs_attention_stages"]:
        stage = run.stage(stage_id)
        review = stage.qwen_reviews[-1] if stage.qwen_reviews else None
        if review is not None and review.issues:
            items.append(f"<li><strong>{html.escape(stage.label)}:</strong> {html.escape(review.issues[0][:220])}</li>")
    return f"<h3>What did not pass</h3><ul>{''.join(items)}</ul>" if items else ""


def _completion_words(run) -> tuple[str, str, str]:
    """What a finished run may claim: "ready" only for an asset a person approved or confirmed."""
    from .autonomy import release_status

    if run.run_id.startswith("tutorial-"):
        return (
            "Sample walkthrough",
            "The sample build is complete",
            "A synthetic example that shows the stages and decisions. No model generated it.",
        )
    status = release_status(run)
    flagged = status["needs_attention_stages"]
    attention = (
        f" The AI judge was not satisfied at {html.escape(', '.join(flagged))}." if flagged else ""
    )
    if status["release_eligible"]:
        return (
            "Build complete",
            "Your validated asset is ready",
            attention.strip(),
        )
    return (
        "Release pending",
        "Release confirmation needed",
        html.escape(str(status["reason"]))[:1].upper() + html.escape(str(status["reason"]))[1:] + "." + attention,
    )


def _policy_panel(run, csrf: str) -> str:
    """Offer human release confirmation only when the run's policy requires it."""
    from .autonomy import release_status

    status = release_status(run)
    if not status["final_approved"] or status["release_eligible"]:
        return ""
    return (
        '<section class=card><h2>Release confirmation</h2>'
        '<p>AI approved the asset. Review the model, then confirm its release.</p>'
        f'<form class=release-confirm method=post action="/run/{html.escape(run.run_id, quote=True)}/confirm-release">'
        f'<input type=hidden name=csrf value="{html.escape(csrf, quote=True)}">'
        '<label for=confirmed-by>Your name</label><input id=confirmed-by name=confirmed_by required maxlength=120>'
        '<button class=primary type=submit>Confirm release</button></form></section>'
    )


def _proposals_html(stage) -> str:
    if not stage.optimizer_proposals:
        return ""
    items = "".join(
        f"<li><strong>{html.escape(str(item.get('operation_id', '')))}</strong> "
        f"({'applied' if item.get('applied') else 'advice only'}, after attempt {html.escape(str(item.get('iteration', '')))}): "
        f"{html.escape(str(item.get('diagnosis', ''))[:240])}"
        f"<br><small class=muted>{html.escape(json.dumps(item.get('overrides', {}), sort_keys=True))}</small></li>"
        for item in stage.optimizer_proposals[-3:]
    )
    return f"<section class=card><h2>What the optimizer changed</h2><ul>{items}</ul></section>"


def _run_page(store: StudioStore, coordinator: StudioCoordinator, run_id: str, csrf: str) -> str:
    run = store.load(run_id)
    stage = run.stage(run.current_stage)
    final_review = stage.stage_id == "D10" and stage.state == "awaiting_review"
    evidence, choices = ("", []) if run.state == "completed" or final_review else _evidence(run, stage)
    events = store.read_events(run_id)[-30:]
    busy = coordinator.busy(run_id) or run.state == "running"
    work_detail = "Waiting for review" if stage.state == "awaiting_review" else html.escape(stage.progress_phase)
    if stage.progress_total and stage.state != "awaiting_review":
        work_detail += (
            f" · {stage.progress_current}/{stage.progress_total} "
            f"{html.escape(stage.progress_unit)}"
        )
    gpu_fraction = (
        min(1.0, (stage.gpu_used_gb or 0.0) / stage.gpu_total_gb)
        if stage.gpu_total_gb
        else 0.0
    )
    gpu_label = (
        f"{stage.gpu_used_gb or 0.0:.1f}/{stage.gpu_total_gb:.1f} GiB"
        if stage.gpu_total_gb
        else ("Waiting for telemetry" if busy else "No telemetry recorded")
    )
    overall_progress = _run_progress(run)
    overall_label = (
        "100% of work; review pending"
        if f"{overall_progress:.0%}" == "100%" and run.state == "awaiting_review"
        else f"{overall_progress:.0%} overall"
    )
    error = _error_block(stage)
    resume = ""
    if run.state in {"failed", "blocked", "created"} and not coordinator.busy(run_id):
        resume = (
            f'<form method=post action="/run/{html.escape(run_id, quote=True)}/resume">'
            f'<input type=hidden name=csrf value="{html.escape(csrf, quote=True)}">'
            '<button class=primary type=submit>Resume build</button></form>'
        )
    tutorial_notice = (
        '<div class="notice tutorial"><strong>Offline tutorial.</strong> This completed example uses '
        'deterministic synthetic evidence. It teaches the interface and is not qualification evidence.</div>'
        if run.run_mode == "tutorial"
        else ""
    )
    motion_notice = (
        '<div class="notice"><strong>Motion support is limited.</strong> '
        'This character’s equipment is not supported by the current motion worker. '
        'A static model can be selected when creating a project.</div>'
        if run.stage("D0").metrics.get("motion_unsupported") and run.stage("D7").applicable else ""
    )
    event_html = "".join(
        f'<div class=event><strong>{html.escape(item["event_type"])}</strong> '
        f'<span class=muted>{html.escape(item["occurred_at"])}</span><br>'
        f'<small>{html.escape(json.dumps(item["payload"], default=str))}</small></div>'
        for item in reversed(events)
    )
    completion = _completion_panel(run) if run.state == "completed" or final_review else ""
    stage_status = (
        "Waiting for your decision"
        if stage.state == "awaiting_review"
        else stage.state.replace("_", " ").title()
    )
    active_card = (
        '<section class=card>'
        f'<div class=section-head><div><p class=eyebrow>Current stage</p>'
        f'<h2><a href="{_stage_url(run.run_id, stage.stage_id)}">'
        f'{html.escape(stage.stage_id)}: {html.escape(stage.label)}</a></h2></div>'
        f'<span class="badge{" needs" if stage.state == "awaiting_review" else ""}">'
        f'{html.escape(stage_status)}</span></div>'
        f'<p id=stage-message>{"" if stage.state == "awaiting_review" else html.escape(_stage_message(stage))}</p>{error}{resume}'
        f'<div class=progress-label><span>Stage work</span><span id=stage-work>{work_detail}</span></div>'
        f'{_progress_bar(stage.progress, label=f"{stage.stage_id} progress", bar_id="active-stage-bar")}'
        '<details class=stage-telemetry><summary>Timing and GPU</summary>'
        f'<p class=muted><span id=stage-attempt>{"Attempt " + str(stage.iteration) if stage.iteration else ""}</span> '
        f'<span id=stage-elapsed>{_duration_badge(stage)}</span></p>'
        '<div class=progress-label><span>Last observed GPU memory</span>'
        f'<span id=gpu-run-label>{gpu_label}</span></div>'
        f'{_progress_bar(gpu_fraction, label="Live GPU memory", bar_id="gpu-run-bar", extra_class="gpu")}'
        '</details></section>'
    )
    alternative_concepts = ""
    if stage.stage_id == "D1":
        alternative_concepts = (
            '<details class="card advanced-drawer"><summary>Add another concept candidate</summary>'
            f'{_manual_qwen_image_form(run, stage, csrf, busy=busy)}'
            f'{_upload_image_form(run, stage, csrf, busy=busy)}</details>'
        )
    decision = _decision_form(run, stage, csrf, choices)
    asked = requirements_block(run)
    asked = f'<section class=card>{asked}</section>' if asked else ""
    changed = repairs_block(run)
    asked += f'<section class=card>{changed}</section>' if changed else ""
    review = decision
    evidence_block = f'{evidence}{alternative_concepts}' if not final_review else completion
    if run.state == "completed":
        active_card = ""
        evidence_block = completion
        review = _policy_panel(run, csrf) if run.run_mode == "production" else ""
    elif final_review:
        active_card = ""
    review_notes = (
        f'{asked}<h2>AI review notes</h2>{_qwen_review(stage)}{_proposals_html(stage)}'
        f'<details><summary>Asset specification</summary>{_spec(run)}</details>'
    )
    technical = (
        '<details class="card advanced-drawer"><summary>Technical stages and project controls</summary>'
        f'<p class=muted>Autonomy {run.autonomy.level} · AI corrections {"on" if run.optimizer.enabled else "off"}</p>'
        f'{_timeline(run, active=stage.stage_id, mark_progress_id=False)}'
        f'{_studio_controls(run, stage, coordinator, csrf, busy=busy)}'
        f'<div class=hero-actions><a class="button secondary" href="/run/{quote(run.run_id, safe="")}/reviewer">Reviewer workflow</a>'
        f'<a class="button secondary" href="/run/{quote(run.run_id, safe="")}/report">Run report</a></div>'
        f'{review_notes}<h2>Run history</h2><div class=events>{event_html}</div></details>'
    )
    run_state = "Waiting for review" if run.state == "awaiting_review" else run.state.replace("_", " ").capitalize()
    headline_detail = f'<p class=lede>{html.escape(run.description)}</p>'
    progress = (
        '<div class=progress-label><span>Whole pipeline</span>'
        f'<span id=overall-run-label>{overall_label}</span></div>'
        f'{_progress_bar(overall_progress, label="Whole pipeline progress", bar_id="overall-run-bar")}'
        if run.state != "completed" else ""
    )
    return (
        '<div class=crumb><a href=/>&larr; Projects</a></div>'
        f'<section class="card hero run-header{" compact" if completion else ""}" data-run-id="{html.escape(run.run_id, quote=True)}" '
        f'data-state="{html.escape(run.state, quote=True)}" '
        f'data-current-stage="{html.escape(run.current_stage, quote=True)}">'
        '<div class=run-summary>'
        f'<h1>{html.escape(run.title)}</h1>{headline_detail}'
        f'<p><span class=badge>{html.escape(run_state)}</span>'
        + (' <span class=badge>Offline tutorial</span>' if run.run_mode == "tutorial" else "")
        + (' <span class=badge>Archived</span>' if run.archived else "")
        + '</p>'
        f'{progress}'
        f'{tutorial_notice}{motion_notice}</div></section>'
        f'<div class="run-workspace{" delivery-layout" if completion else ""}"><aside class=stage-rail>{_phase_rail(run, stage.stage_id)}</aside>'
        f'<div class=workspace-main>{active_card}{evidence_block}</div>'
        f'<aside class=review-panel>{review}</aside></div>'
        f'{technical}'
        + ('<script src="/static/studio.js" defer></script>' if busy else "")
    )


def _run_card(run) -> str:
    settled = sum(1 for item in run.stages if item.state in {"approved", "skipped"})
    total = max(len(run.stages), 1)
    overall_progress = _run_progress(run)
    waiting = run.state == "awaiting_review"
    attention = (
        '<span class="badge needs">Needs your decision</span>'
        if waiting
        else (
            '<span class="badge" style="background:#4a2220">Stopped</span>'
            if run.state in {"failed", "blocked"}
            else f"<span class=badge>{html.escape(run.state)}</span>"
        )
    )
    description = run.description if len(run.description) <= 240 else run.description[:237] + "..."
    stage = run.stage(run.current_stage) if any(
        item.stage_id == run.current_stage for item in run.stages
    ) else run.stages[0]
    archived_badge = '<span class=badge>Archived</span> ' if run.archived else ""
    tutorial_badge = (
        '<span class="badge">Offline tutorial</span> ' if run.run_mode == "tutorial" else ""
    )
    preview = next(
        (
            item
            for stage_item in reversed(run.stages)
            for item in reversed(stage_item.evidence)
            if item.media_type.startswith("image/")
        ),
        None,
    )
    thumbnail = (
        f'<a href="/run/{quote(run.run_id)}"><img class="project-thumb" loading="lazy" '
        f'src="{_artifact_url(run.run_id, preview.relative_path)}" '
        f'alt="Preview for {html.escape(run.title, quote=True)}"></a>'
        if preview is not None
        else '<div class="project-thumb project-thumb-empty" aria-hidden="true">◇</div>'
    )
    return (
        '<section class="card run-card">'
        f'{thumbnail}'
        f'<h2><a href="/run/{quote(run.run_id)}">{html.escape(run.title)}</a></h2>'
        f'<p>{archived_badge}{tutorial_badge}{attention} <span class=badge>{html.escape(stage.stage_id)} '
        f"{html.escape(stage.label)}</span> <span class=badge>{settled}/{total} stages settled</span></p>"
        f'<div class=progress-label><span>Pipeline progress</span><span>{overall_progress:.0%}</span></div>'
        f'{_progress_bar(overall_progress, label=f"{run.title} pipeline progress")}'
        f"<p>{html.escape(description)}</p>"
        f'<p class=muted>{html.escape(run.run_id)} · profile {html.escape(run.profile)} · '
        f"updated {html.escape(run.updated_at.isoformat(timespec='seconds'))}</p>"
        f'<div class="card-action"><a class="button{" primary" if waiting else ""}" href="/run/{quote(run.run_id)}">'
        f'{"Review" if waiting else "Project"}</a></div></section>'
    )


def _dashboard(store: StudioStore, csrf: str, *, show_archived: bool = False) -> str:
    # Runs arrive newest-first; float the ones blocked on a human above them,
    # because in a human-gated compiler an idle gate is the only thing that
    # actually stops the machine. Archived runs are hidden by default -- see
    # StudioRun.archived -- but never dropped from StudioStore.list() itself,
    # only from what this page chooses to show.
    all_runs = store.list()
    archived_count = sum(1 for run in all_runs if run.archived)
    runs = all_runs if show_archived else [run for run in all_runs if not run.archived]
    runs = sorted(runs, key=lambda item: item.state != "awaiting_review")
    waiting = sum(1 for run in runs if run.state == "awaiting_review")
    toggle = ""
    if archived_count:
        toggle = (
            '<p class=muted><a href="/?archived=1">Show ' + str(archived_count) + " archived run"
            + ("" if archived_count == 1 else "s") + "</a></p>"
            if not show_archived
            else '<p class=muted><a href="/">Hide archived runs</a></p>'
        )
    if not runs:
        return (
            '<section class="card hero empty-state"><div><p class=eyebrow>Local 3D production workspace</p>'
            '<span class=visually-hidden>Asset production runs</span>'
            '<h1>Turn a written brief into reviewable 3D evidence</h1>'
            '<p class=lede>Start with a guided offline project, configure your local generation stack, '
            'or inspect this computer before creating anything.</p>'
            f'{toggle}'
            '<div class=choice-grid>'
            '<article class=choice-card><div class=choice-icon aria-hidden=true>▶</div>'
            '<h2>Learn the workflow</h2><p><strong>Synthetic walkthrough:</strong> a completed cargo-crate project with real '
            'local files, review decisions, and a downloadable GLB. Nothing to download first.</p>'
            '<form method=post action=/demo><input type=hidden name=csrf '
            f'value="{html.escape(csrf, quote=True)}"><button class="primary block" type=submit>'
            'Try sample project</button></form></article>'
            '<article class=choice-card><div class=choice-icon aria-hidden=true>＋</div>'
            '<h2>Create an asset</h2><p>Describe the result you need. Studio preserves every candidate, '
            'review, and human gate as the project moves forward.</p>'
            '<a class="button block" href=/new>Configure and create</a></article>'
            '<article class=choice-card><div class=choice-icon aria-hidden=true>⇩</div>'
            '<h2>Set up your AI models</h2><p>Pick the local models, see their size and terms, and download them '
            'with a progress bar. Everything is checked against a pinned checksum.</p>'
            '<a class="button block" href=/setup>Set up models</a></article>'
            '<article class=choice-card><div class=choice-icon aria-hidden=true>✓</div>'
            '<h2>Check your system</h2><p>See which local services, models, and tools are ready before '
            'you start a production project.</p>'
            '<a class="button secondary block" href=/doctor>Check this computer</a></article>'
            '</div></div></section>'
        )

    attention_runs = [run for run in runs if run.state == "awaiting_review"]
    recent_runs = [run for run in runs if run.state != "awaiting_review"]
    attention = (
        '<div class=section-head><div><p class=eyebrow>Needs review</p><h2>Your decision is next</h2></div>'
        f'<p>{len(attention_runs)} waiting for your decision</p></div>'
        '<div class=project-grid>' + "".join(_run_card(run) for run in attention_runs) + "</div>"
        if attention_runs
        else ""
    )
    shown_recent = recent_runs or ([] if attention_runs else runs)
    recent = (
        '<div class=section-head><div><p class=eyebrow>Projects</p><h2>Recent work</h2></div>'
        f'<p>{len(runs)} active and visible</p></div><div class=project-grid>'
        + "".join(_run_card(run) for run in shown_recent)
        + "</div>"
        if shown_recent
        else ""
    )
    return (
        '<section class=dashboard-shell><div class=dashboard-main>'
        '<section class="card hero"><p class=eyebrow>Project dashboard</p><h1>Your 3D projects</h1>'
        '<p class=lede>Continue a review, inspect completed evidence, or start from a new brief.</p>'
        f'{toggle}</section>{attention}{recent}</div>'
        '<aside class=dashboard-aside aria-label="Project actions">'
        '<section class=card><h2>Create</h2><p class=muted>Start a project from a written brief and '
        'choose the local tools that will produce it.</p><a class="button primary block" href=/new>'
        'New asset</a></section>'
        '<section class=card><h2>Workspace</h2><p><a href=/doctor>System readiness</a></p>'
        '<p><a href=/golden>Developer golden corpus</a></p></section>'
        f'{_agreement_card(all_runs)}'
        '</aside></section>'
    )


def _agreement_card(runs) -> str:
    """How often the AI judge and people agree, once there are enough decisions to say anything."""
    from .agreement import agreement_report

    report = agreement_report(runs)
    if not report["stages"]:
        return ""
    rows = "".join(
        f"<tr><th scope=row>{html.escape(stage_id)}</th><td>{entry['examples']}</td>"
        f"<td>{entry['agreement']:.0%}</td></tr>"
        for stage_id, entry in report["stages"].items()
    )
    advice = "".join(
        f"<li>{html.escape(entry['advice'])}</li>"
        for entry in report["stages"].values()
        if entry["suggested_min_judge_confidence"] is not None
    )
    return (
        '<section class=card><h2>AI judge vs. people</h2>'
        '<p class=muted>How often the judge&#39;s own verdict matched the decision a person made.</p>'
        '<table><thead><tr><th>Stage</th><th>Decisions</th><th>Agree</th></tr></thead>'
        f'<tbody>{rows}</tbody></table>{f"<ul>{advice}</ul>" if advice else ""}</section>'
    )


def _active_runs_payload(store: StudioStore) -> list[dict[str, Any]]:
    """Runs genuinely in flight or waiting on a human, for the header strip.

    Deliberately narrower than the dashboard: "created" hasn't produced
    anything yet, "blocked"/"failed"/"completed" are stopped states the
    dashboard already surfaces. Archived runs are excluded for the same
    reason the dashboard hides them by default -- the user said they were
    done with it.
    """
    active = [
        run
        for run in store.list()
        if not run.archived and run.state in {"running", "awaiting_review"}
    ]
    active.sort(key=lambda run: run.state != "awaiting_review")
    return [
        {
            "run_id": run.run_id,
            "title": run.title,
            "state": run.state,
            "current_stage": run.current_stage,
        }
        for run in active
    ]


def _available_profiles() -> list[str]:
    directory = profiles_dir()
    if not directory.is_dir():
        return ["simple"]
    names = sorted(p.stem for p in directory.glob("*.toml") if p.stem != "base")
    return names or ["simple"]


def _service_unavailable_detail(remedy: str) -> str:
    """A human status for the New-asset service widget's offline case.

    _json_get's raw failure text is "<ExceptionType>: <message>", e.g.
    "URLError: <urlopen error timed out>" or, on Windows, "URLError:
    <urlopen error [WinError 10061] ... actively refused it>". That is
    accurate and meaningless to someone who just typed a prompt -- it
    names neither what is missing nor what to do. This names both.
    """
    return f"not running or not reachable -- {remedy}. See /doctor for the full check."


_REVIEWER_NAMES = {"": "Profile default", "localdeploy": "LocalDeploy", "ollama": "Ollama",
                   "openai": "OpenAI API", "anthropic": "Claude API"}


def _reviewer_endpoint(provider: str, configured: str) -> str:
    if provider in CLOUD_REVIEWERS:
        return CLOUD_REVIEWERS[provider][0]
    if provider == "ollama":
        return _ollama_url() + "/v1"
    if provider == "localdeploy":
        loopback = urlparse(configured)
        if loopback.hostname in {"127.0.0.1", "::1", "localhost"} and loopback.port != 11434:
            return configured
        return "http://127.0.0.1:8000/v1"
    if not provider:
        return configured
    raise ValueError("Unknown reviewer provider.")


def _setup_options(profile: str, provider: str = "") -> dict[str, Any]:
    """Profile defaults plus live model choices for the new-run form.

    Service discovery is advisory: an offline ComfyUI or reviewer returns an
    empty list and a visible status, while the form remains usable with typed
    model ids. This keeps startup and profile editing independent of external
    service availability.
    """
    resolved = resolve_settings(profile=profile)
    defaults = studio_overrides(resolved)
    comfy_url = str(defaults.get("comfy_url", "http://127.0.0.1:8188")).rstrip("/")
    reviewer_url = _reviewer_endpoint(provider, str(defaults.get("localdeploy_url", ""))).rstrip("/")
    remote = cloud_provider(reviewer_url)
    endpoints = {
        "checkpoints": f"{comfy_url}/models/checkpoints",
        "diffusion_models": f"{comfy_url}/models/diffusion_models",
        "text_encoders": f"{comfy_url}/models/text_encoders",
        "vae": f"{comfy_url}/models/vae",
    }
    with ThreadPoolExecutor(max_workers=len(endpoints) + 1) as pool:
        futures = {name: pool.submit(_json_get, url) for name, url in endpoints.items()}
        reviewer_future = pool.submit(reviewer_models, reviewer_url)
        results = {name: future.result() for name, future in futures.items()}
        try:
            discovered_models = reviewer_future.result()
        except Exception:
            discovered_models = None

    def string_list(value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return sorted(str(item) for item in value if isinstance(item, str))

    checkpoints = string_list(results["checkpoints"][0])
    diffusion_models = string_list(results["diffusion_models"][0])
    text_encoders = string_list(results["text_encoders"][0])
    vaes = string_list(results["vae"][0])
    qwen_ready = all(
        required in installed
        for required, installed in (
            ("qwen_image_2512_fp8_e4m3fn.safetensors", diffusion_models),
            ("qwen_2.5_vl_7b_fp8_scaled.safetensors", text_encoders),
            ("qwen_image_vae.safetensors", vaes),
        )
    )
    z_image_ready = all(
        required in installed
        for required, installed in (
            ("z_image_turbo_int8_convrot.safetensors", diffusion_models),
            ("qwen_3_4b_fp8_mixed.safetensors", text_encoders),
            ("ae.safetensors", vaes),
        )
    )
    comfy_ready = any(result[0] is not None for result in results.values())
    return {
        "defaults": {
            key: value
            for key, value in defaults.items()
            if key in {
                "concept_backend",
                "checkpoint",
                "model",
                "spec_strategy",
                "concept_steps",
                "concept_cfg",
                "concept_candidates",
                "device_policy",
            }
            and value is not None
            and (key != "model" or not remote)
        },
        "checkpoints": checkpoints,
        "diffusion_models": diffusion_models,
        "review_models": discovered_models or [],
        "reviewer_is_cloud": remote is not None,
        "model_parameters": parameter_template(resolved.values),
        "qwen_image_2512_ready": qwen_ready,
        "z_image_turbo_ready": z_image_ready,
        "services": {
            "comfyui": {
                "ready": comfy_ready,
                "detail": (
                    results["checkpoints"][1]
                    if comfy_ready
                    else _service_unavailable_detail("start ComfyUI")
                ),
            },
            "reviewer": {
                "ready": discovered_models is not None,
                "detail": (
                    "Connected" if discovered_models is not None
                    else "Connect your API key in Setup" if remote
                    else "Start LocalDeploy or Ollama in Setup"
                ),
            },
        },
    }


def _services_needed(
    missing: list[dict[str, str]],
    description: str,
    profile: str,
    csrf: str,
    *,
    intended_use: str = "",
    must_have_features: str = "",
    generation_options: dict[str, str] | None = None,
    pending_image: str = "",
) -> str:
    """What to start, instead of a run that would fail on its first call.

    Deliberately not phrased as an error: nothing went wrong, a required
    local service simply is not running yet. The description is carried
    back into the form so retrying costs one click, not retyping.
    """
    rows = "".join(
        f'<li><strong>{html.escape(item["name"])}</strong> '
        f'<span class="badge needs">Needs setup</span><br>'
        f'<span>{html.escape(item["remedy"])}</span></li>'
        for item in missing
    )
    option_fields = "".join(
        f'<input type=hidden name="{html.escape(key, quote=True)}" '
        f'value="{html.escape(value, quote=True)}">'
        for key, value in (generation_options or {}).items()
    )
    return (
        '<section class="card hero"><h1>Finish AI setup</h1>'
        f'<ul class="decisions">{rows}</ul>'
        '<p><a class="button secondary" href="/setup" target=_blank rel=noopener>Models and providers</a></p>'
        '<form method=post action=/runs>'
        f'<input type=hidden name=csrf value="{csrf}">'
        f'<input type=hidden name=description value="{html.escape(description, quote=True)}">'
        f'<input type=hidden name=profile value="{html.escape(profile, quote=True)}">'
        f'<input type=hidden name=intended_use value="{html.escape(intended_use, quote=True)}">'
        f'<input type=hidden name=must_have_features value="{html.escape(must_have_features, quote=True)}">'
        f'{option_fields}'
        + (
            f'<input type=hidden name=pending_image value="{html.escape(pending_image, quote=True)}">'
            '<p class=muted>Your reference picture is kept and will be used when you try again.</p>'
            if pending_image else ""
        )
        + '<button class=primary type=submit>Try again</button>'
        + f'<a class=button href="/new?prompt={quote(description)}">Edit brief</a>'
        + "</form></section>"
    )


def _hint(text: str) -> str:
    """A small "?" badge next to a label that reveals `text` on hover or
    keyboard focus. Pure CSS (see .hint in the Studio stylesheet), so it works without the
    page's JS having loaded. Replaces the New-asset form's previous pattern
    of a permanent <p class=muted> paragraph under every field -- accurate
    but the reason the panel read as a wall of text before anyone touched a
    control."""
    return f'<span class=hint tabindex=0>?<span class=tip>{html.escape(text)}</span></span>'


def _reviewer_options(selected: str = "") -> str:
    return "".join(
        f'<option value="{name}"{" selected" if name == selected else ""}>{label}</option>'
        for name, label in _REVIEWER_NAMES.items()
    )


_PROFILE_HELP = {
    "simple": "Standard quality. You choose the concept and review the final model.",
    "advanced": "Finer mesh settings and more review stops. Takes longer to build.",
    "8gb": "Smaller local reviewer and SDXL, tuned for an 8 GB GPU.",
    "hands-off": "AI handles every review, including final approval.",
}


def _use_options() -> str:
    options = []
    for use in (*INTENDED_USE_OUTPUT_BUDGETS, "Research or evaluation"):
        limits = INTENDED_USE_OUTPUT_BUDGETS.get(use)
        help_text = (
            f'Targets {limits["max_triangles"]:,.0f} triangles and a {limits["max_glb_megabytes"]:g} MB GLB.'
            if limits else "Uses the profile’s export limits."
        )
        options.append(f'<option data-help="{html.escape(help_text, quote=True)}">{html.escape(use)}</option>')
    return "".join(options)


def _new_form(csrf: str, preset_description: str = "", provider: str = "") -> str:
    profiles = _available_profiles()
    recommended_profile = recommend_stack(detect_hardware()).profile
    default = (
        recommended_profile
        if recommended_profile in profiles
        else "simple"
        if "simple" in profiles
        else profiles[0]
    )
    defaults = studio_overrides(resolve_settings(profile=default))
    options = "".join(
        f'<option value="{html.escape(name, quote=True)}" data-help="'
        f'{html.escape(_PROFILE_HELP.get(name, "Uses your saved model and workflow defaults."), quote=True)}"'
        f'{" selected" if name == default else ""}>{html.escape(name)}</option>'
        for name in profiles
    )
    backend_default = html.escape(str(defaults.get("concept_backend", "auto")))
    strategy_default = html.escape(str(defaults.get("spec_strategy", "monolithic")))
    checkpoint_default = html.escape(str(defaults.get("checkpoint", "")))
    model_default = html.escape(str(defaults.get("model", "")))
    steps_default = html.escape(str(defaults.get("concept_steps", 30)))
    cfg_default = html.escape(str(defaults.get("concept_cfg", 6.0)))
    candidates_default = html.escape(str(defaults.get("concept_candidates", 3)))
    device_default = html.escape(str(defaults.get("device_policy", "prefer_gpu")))
    return (
        '<div class=crumb><a href=/>&larr; Projects</a></div><section class=create-shell>'
        '<div class="card hero"><h1>New project</h1>'
        '<form method=post action=/runs enctype=multipart/form-data data-setup-options>'
        f'<input type=hidden name=csrf value="{html.escape(csrf, quote=True)}">'
        '<label for=description>Asset brief</label><textarea id=description name=description minlength=20 maxlength=12000 required '
        'placeholder="A weathered stone well with an iron crank, built as a static game prop...">'
        f'{html.escape(preset_description)}</textarea>'
        '<p class=field-hint>A description or reference image is enough to start.</p>'
        '<label for=source-image>Reference image <span class=muted>(optional)</span></label>'
        '<input id=source-image name=source_image type=file accept="image/png,image/jpeg,image/webp">'
        '<label for=delivery-mode>Asset delivery</label><select id=delivery-mode name=delivery_mode>'
        '<option value=auto>Choose from my request</option>'
        '<option value=static>Static model</option></select>'
        '<p class=field-hint>Choose a static model to finish without rigging or motion.</p>'
        '<div class=form-grid><div><label for=autonomy>How often should Studio ask you?</label>'
        '<select id=autonomy name=autonomy>'
        '<option value="">Profile default</option>'
        '<option value=1>Guided · Every review</option>'
        '<option value=2>Checkpoints · Concept and final model</option>'
        '<option value=3>Autopilot · AI reviews</option></select></div>'
        '<div><label for=optimizer>AI corrections</label><select id=optimizer name=optimizer>'
        '<option value="">Profile default</option><option value=on>On · Propose targeted fixes</option>'
        '<option value=off>Off</option></select></div></div>'
        '<div class=form-grid><div><label for=intended-use>Intended use <span class=muted>(optional)</span></label>'
        '<select id=intended-use name=intended_use><option value="" data-help="Uses the profile’s export limits.">Default</option>'
        f'{_use_options()}</select><p id=use-help class=field-hint>Sets the triangle and export file size targets.</p></div>'
        '<div><label for=must-have>Must-have features <span class=muted>(optional)</span></label>'
        '<input id=must-have name=must_have_features maxlength=1000 placeholder="For example: separate crank, clean silhouette"></div></div>'
        # Collapsed for "simple" (the point of that profile is exactly not
        # needing to see a checkpoint or device-policy field) and open for
        # anything else, since "advanced" and "8gb" both depend on values in
        # here. Still a plain <details>, so a simple-profile user who wants
        # one override can always click it open themselves -- this only
        # changes the default, not the access.
        f'<details class=options{" open" if provider else ""}>'
        '<summary>Options</summary>'
        f'<label for=profile>Configuration profile</label><select id=profile name=profile>{options}</select>'
        f'<p id=profile-help class=field-hint>{html.escape(_PROFILE_HELP.get(default, "Uses your saved defaults."))}</p>'
        '<label for=reviewer-provider>Reviewer provider</label>'
        f'<select id=reviewer-provider name=reviewer_provider>{_reviewer_options(provider)}</select>'
        '<p id=cloud-review-note class=field-hint hidden>Cloud reviewers receive your brief and review images and can incur API charges.</p>'
        '<div class=option-grid>'
        # Costs quoted in the option text and hints below are wall-clock per
        # candidate at 768x1024 on an 8 GB RTX 3080, taken from a real
        # side-by-side run of one prompt through every backend -- not vendor
        # claims. D1 renders `concept_candidates` of these per iteration and
        # re-runs the whole set on rejection, so the per-image figure is the
        # one that decides whether a run finishes tonight.
        f'<div><label for=concept-backend>Text-to-2D backend{_hint("Which model renders D1 concept images. Qwen and Z-Image ignore the checkpoint field below; SDXL uses it.")}</label>'
        '<select id=concept-backend name=concept_backend>'
        f'<option value="">Profile default: {backend_default}</option>'
        '<option value=auto>Auto · Use installed models</option>'
        '<option value=z_image_turbo>Z-Image Turbo</option>'
        '<option value=qwen_image_2512>Qwen Image 2512</option>'
        '<option value=sdxl>SDXL</option>'
        '</select></div>'
        f'<div><label for=checkpoint>SDXL / custom checkpoint{_hint("Only read when the backend above is SDXL. Leave blank to use the profile default.")}</label>'
        f'<input id=checkpoint name=checkpoint list=installed-checkpoints maxlength=300 placeholder="Profile default: {checkpoint_default}">'
        '<datalist id=installed-checkpoints></datalist></div>'
        '<div><label for=surface-backend>Surface painting</label>'
        '<select id=surface-backend name=surface_backend>'
        '<option value="">Profile default</option><option value=views>Multiview painter</option>'
        '<option value=trellis2>Reference-matched texture (experimental)</option></select>'
        '<p class=field-hint>Reference-matched texturing needs a configured TRELLIS.2 worker. Static assets only.</p></div>'
        '<div><label for=texture-size>Texture detail</label>'
        '<select id=texture-size name=texture_size><option value="">Profile default</option>'
        '<option value=1024>1K</option><option value=2048>2K</option><option value=4096>4K</option></select>'
        '<p class=field-hint>For reference-matched texturing. Larger textures need more memory and time.</p></div>'
        f'<div><label for=review-model>Reviewer model{_hint("The vision model that compares D1 candidates and drives every later review gate. Leave blank to use the profile default.")}</label>'
        f'<input id=review-model name=model list=installed-review-models maxlength=300 placeholder="Default: {model_default}">'
        '<datalist id=installed-review-models></datalist></div>'
        f'<div><label for=spec-strategy>D0 spec strategy{_hint("How your description becomes the typed asset contract. Chunked suits local models such as qwen3.5:9b; Monolithic expects a 27B-class model.")}</label>'
        '<select id=spec-strategy name=spec_strategy>'
        f'<option value="">Profile default: {strategy_default}</option>'
        '<option value=chunked>Chunked — for 7–9B local models</option>'
        '<option value=monolithic>Monolithic — 27B-class models</option>'
        '</select></div>'
        f'<div><label for=concept-steps>Concept steps{_hint("Diffusion steps per D1 candidate. More steps cost more time for usually sharper detail.")}</label>'
        f'<input id=concept-steps name=concept_steps type=number min=1 max=150 placeholder="Profile default: {steps_default}"></div>'
        f'<div><label for=concept-cfg>Concept CFG{_hint("How closely the render follows the prompt. Higher is more literal and less varied; lower allows more creative drift.")}</label>'
        f'<input id=concept-cfg name=concept_cfg type=number min=0.1 max=30 step=0.1 placeholder="Profile default: {cfg_default}"></div>'
        f'<div><label for=concept-candidates>Sequential candidate budget{_hint("How many D1 concepts to generate one after another before the reviewer compares the best few. More candidates cost more time but improve the odds of a keeper.")}</label>'
        f'<input id=concept-candidates name=concept_candidates type=number min=2 max=12 placeholder="Profile default: {candidates_default}"></div>'
        f'<div><label for=device-policy>Device policy{_hint("Whether inference may fall back to CPU when the GPU will not fit it. Prefer GPU allows a silent, much slower fallback; GPU compute only fails fast instead. Check the System page for this machine's recommendation.")}</label>'
        '<select id=device-policy name=device_policy>'
        f'<option value="">Profile default: {device_default}</option>'
        '<option value=gpu_compute_only>GPU compute only — requires live telemetry</option>'
        '<option value=prefer_gpu>Prefer GPU — CPU inference allowed</option>'
        '<option value=strict_device_only>Strict device only — experimental</option>'
        '</select></div>'
        '</div><details class=model-parameters><summary>Model parameters (TOML)</summary>'
        '<p class=field-hint>Override reconstruction (D2), mesh cleanup (D3), or painting (D8) for this project.</p>'
        '<label for=model-parameters>Overrides</label>'
        '<textarea id=model-parameters name=model_parameters maxlength=4000 spellcheck=false></textarea>'
        '<button id=copy-parameters class=secondary type=button>Load profile values</button></details>'
        '</details><div class=hero-actions><button class=primary type=submit>Create project</button>'
        '<a class="button ghost" href=/>Cancel</a></div></form></div>'
        '<aside class="card create-aside"><h2>AI setup</h2>'
        '<p id=setup-service-status class=service-status role=status aria-live=polite>Checking services…</p>'
        '<a class="button secondary" href=/setup target=_blank rel=noopener>Models and providers</a>'
        '</aside></section>'
        '<script src="/static/studio.js" defer></script>'
    )


_CONCEPT_BACKENDS = {"auto", "qwen_image_2512", "qwen_image_edit_2511", "sdxl", "z_image_turbo"}
_SPEC_STRATEGIES = {"monolithic", "chunked"}
_DEVICE_POLICIES = {"prefer_gpu", "gpu_compute_only", "strict_device_only"}


def _policy_overrides(values: dict[str, str]) -> dict[str, Any]:
    """The autonomy level and optimizer switch from the New Project form; blank means inherit the profile."""
    result: dict[str, Any] = {}
    level = values.get("autonomy", "").strip()
    if level:
        if level not in {"1", "2", "3"}:
            raise ValueError("autonomy must be 1, 2 or 3")
        result["autonomy"] = {"level": int(level)}
    optimizer = values.get("optimizer", "").strip()
    if optimizer:
        if optimizer not in {"on", "off"}:
            raise ValueError("AI corrections must be on or off")
        result["optimizer"] = {"enabled": optimizer == "on"}
    return result


_HELD_PICTURE = re.compile(r"^[0-9a-f]{32}\.(png|jpg|webp)$")
_HELD_PICTURE_SECONDS = 24 * 3600


def _picture_extension(data: bytes) -> str:
    """The extension an uploaded reference picture is stored under, or the plain reason it cannot be used."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
            image_format = (probe.format or "PNG").lower()
    except Exception as exc:
        raise ValueError(f"the reference image is not a readable picture: {type(exc).__name__}") from exc
    extension = {"jpeg": ".jpg", "png": ".png", "webp": ".webp"}.get(image_format)
    if extension is None:
        raise ValueError("the reference image must be a PNG, JPEG or WebP file")
    return extension


def _hold_picture(workspace: Path, data: bytes, extension: str) -> str:
    """Keep a picture while the person starts the services it needs: a browser cannot refill a file field, so
    without this the retry silently became a text-only project. Held pictures expire after a day."""
    folder = workspace / "pending_uploads"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        if _HELD_PICTURE.match(old.name) and time.time() - old.stat().st_mtime > _HELD_PICTURE_SECONDS:
            old.unlink(missing_ok=True)
    name = f"{secrets.token_hex(16)}{extension}"
    (folder / name).write_bytes(data)
    return name


def _held_picture(workspace: Path, name: str) -> Path:
    path = workspace / "pending_uploads" / name
    if not _HELD_PICTURE.match(name) or not path.is_file():
        raise ValueError("the reference picture from your earlier attempt is no longer held; please choose it again")
    return path


def _new_run_overrides(values: dict[str, str], profile: str) -> dict[str, Any]:
    """Merge optional browser fields over one resolved profile.

    Empty fields intentionally do not become empty run settings; they mean
    "inherit" so switching profiles keeps working exactly as it did before
    the advanced controls were added.
    """
    result = studio_overrides(resolve_settings(profile=profile))
    delivery_mode = values.get("delivery_mode", "auto").strip() or "auto"
    if delivery_mode not in {"auto", "static"}:
        raise ValueError("Unknown asset delivery choice.")
    result["delivery_mode"] = delivery_mode
    result["localdeploy_url"] = _reviewer_endpoint(
        values.get("reviewer_provider", "").strip(), str(result.get("localdeploy_url", "")),
    )
    if cloud_provider(result["localdeploy_url"]) and not values.get("model", "").strip():
        raise ValueError("Choose a vision-capable model ID for your cloud reviewer.")
    if values.get("model_parameters", "").strip():
        result["stage_parameters"] = parse_stage_parameters(values["model_parameters"])
    surface_backend = values.get("surface_backend", "").strip()
    if surface_backend:
        if surface_backend not in {"views", "trellis2"}:
            raise ValueError("Unknown surface painter.")
        if surface_backend == "trellis2" and not resolve_settings(profile=profile).get("stages.D8.trellis2_command"):
            raise ValueError("Reference-matched texturing needs a configured TRELLIS.2 worker. See the worker guide.")
        result.setdefault("stage_parameters", {}).setdefault("D8", {})["backend"] = surface_backend
    texture_size = values.get("texture_size", "").strip()
    if texture_size:
        if texture_size not in {"1024", "2048", "4096"}:
            raise ValueError("Texture detail must be 1K, 2K, or 4K.")
        result.setdefault("stage_parameters", {}).setdefault("D8", {})["trellis2_texture_size"] = int(texture_size)
    for key, extra in _policy_overrides(values).items():
        result[key] = {**result.get(key, {}), **extra}
    backend = values.get("concept_backend", "").strip()
    if backend:
        if backend not in _CONCEPT_BACKENDS:
            raise ValueError(f"unknown text-to-2D backend: {backend}")
        result["concept_backend"] = backend
    strategy = values.get("spec_strategy", "").strip()
    if strategy:
        if strategy not in _SPEC_STRATEGIES:
            raise ValueError(f"unknown D0 spec strategy: {strategy}")
        result["spec_strategy"] = strategy
    device_policy = values.get("device_policy", "").strip()
    if device_policy:
        if device_policy not in _DEVICE_POLICIES:
            raise ValueError(f"unknown device policy: {device_policy}")
        result["device_policy"] = device_policy
    for key in ("checkpoint", "model"):
        value = values.get(key, "").strip()
        if value:
            result[key] = value
    raw_steps = values.get("concept_steps", "").strip()
    if raw_steps:
        try:
            steps = int(raw_steps)
        except ValueError as exc:
            raise ValueError("concept steps must be a whole number from 1 to 150") from exc
        if not 1 <= steps <= 150:
            raise ValueError("concept steps must be a whole number from 1 to 150")
        result["concept_steps"] = steps
    raw_cfg = values.get("concept_cfg", "").strip()
    if raw_cfg:
        try:
            cfg = float(raw_cfg)
        except ValueError as exc:
            raise ValueError("concept CFG must be a number greater than 0 and no more than 30") from exc
        if not 0 < cfg <= 30:
            raise ValueError("concept CFG must be a number greater than 0 and no more than 30")
        result["concept_cfg"] = cfg
    raw_candidates = values.get("concept_candidates", "").strip()
    if raw_candidates:
        try:
            candidates = int(raw_candidates)
        except ValueError as exc:
            raise ValueError("concept candidates must be a whole number from 2 to 12") from exc
        if not 2 <= candidates <= 12:
            raise ValueError("concept candidates must be a whole number from 2 to 12")
        result["concept_candidates"] = candidates
    return result


def _worker_report() -> list[dict[str, Any]]:
    """Live worker readiness, the same check `python -m text2model_forge workers` runs.

    /doctor used to list only the *names* bound in config.local.toml, which
    says nothing about whether any of them can actually run -- the one
    question the page exists to answer. Failures are reported per worker
    rather than raised: a single unreadable manifest must not blank the page.
    """
    try:
        manifests = load_manifests()
    except Exception as exc:
        return [{"worker_id": "(manifests)", "ready": False, "health_error": f"{type(exc).__name__}: {exc}"}]
    config = load_local_config()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            worker_id: pool.submit(
                preflight,
                manifest,
                command_prefix=(binding.command_prefix if (binding := worker_binding(config, worker_id)) else None),
                timeout_seconds=1.5,
            )
            for worker_id, manifest in manifests.items()
        }
        report = []
        for worker_id, future in futures.items():
            try:
                report.append(future.result())
            except Exception as exc:
                report.append(
                    {"worker_id": worker_id, "ready": False, "health_error": f"{type(exc).__name__}: {exc}"}
                )
    return sorted(report, key=lambda item: (item.get("ready") is not True, item["worker_id"]))



def _preflight_report():
    """Hardware + every cross-stage check, for the System page."""
    from .hardware import detect_hardware, recommend_stack
    from .preflight import run_preflight

    try:
        hardware, checks = run_preflight(profile="simple", deep=False)
        return hardware, checks, recommend_stack(hardware)
    except Exception as exc:  # a broken check must not blank the page
        from .hardware import HardwareProfile
        from .preflight import Check

        blank = HardwareProfile()
        return (
            blank,
            [Check(name="preflight", status="fail", detail=f"{type(exc).__name__}: {exc}")],
            recommend_stack(blank),
        )


_STATUS_BADGE = {"ok": "", "warn": " needs", "fail": " needs", "skip": ""}


def _preflight_html(hardware, checks, recommendation) -> str:
    failures = [check for check in checks if check.status == "fail"]
    rows = "".join(
        f'<li><span class="badge{_STATUS_BADGE.get(check.status, "")}">{html.escape(check.status)}</span> '
        f"<strong>{html.escape(check.name)}</strong><br>"
        f"<span class=muted>{html.escape(check.detail)}</span>"
        + (
            f'<br><span class=warning>fix: {html.escape(check.remedy)}</span>'
            if check.remedy and check.status in {"fail", "warn"}
            else ""
        )
        + "</li>"
        for check in checks
    )
    headline = (
        f'<p class=error>{len(failures)} assumption{"" if len(failures) == 1 else "s"} '
        "will fail this run. Each one below would otherwise surface several stages in.</p>"
        if failures
        else '<p class="good">Every cross-stage assumption holds on this machine.</p>'
    )
    reasons = "".join(f"<li>{html.escape(reason)}</li>" for reason in recommendation.reasons)
    return (
        '<h2 style="margin-top:18px">Preflight</h2>'
        f"{headline}"
        f'<ul class="decisions">{rows}</ul>'
        f'<details style="margin-top:12px"><summary>Recommended stack for this hardware '
        f"(profile {html.escape(recommendation.profile)})</summary>"
        f"<p><span class=badge>reviewer {html.escape(recommendation.reviewer_size)}</span> "
        f"<span class=badge>spec_strategy {html.escape(recommendation.spec_strategy)}</span> "
        f"<span class=badge>voxel_fraction {recommendation.voxel_fraction}</span></p>"
        f"<ul>{reasons}</ul></details>"
    )


def _setup_page(installer: ModelInstaller, csrf: str, connected: str = "", key_error: str = "") -> str:
    """First-run model setup: what is installed, what each model costs and under what terms, one button."""
    import sys

    platform = {"win32": "windows", "darwin": "darwin"}.get(sys.platform, "linux")
    hardware = detect_hardware()
    vram = hardware.vram_total_gb
    rows = installer.overview(platform)
    recommended = set(recommended_models(vram))
    reviewer_down = next((row for row in rows if row["reviewer_server_reachable"] is False), None)
    token = html.escape(csrf, quote=True)

    def row_html(row: dict[str, Any]) -> str:
        installed = row["installed"]
        ticked = " checked" if (
            row["model_id"] in recommended and not installed and row["reviewer_server_reachable"] is not False
        ) else ""
        gb = row["total_bytes"] / 1024**3
        size = f"{gb:.1f} GB" if gb >= 0.5 else f"{row['total_bytes'] / 1024**2:.0f} MB"
        terms = (
            f'<label class=accept><input type=checkbox form=install-form name=accept value="{html.escape(row["model_id"])}"> '
            f'I accept the terms: <a href="{html.escape(row["license_url"])}" target=_blank rel=noopener>{html.escape(row["license_name"])}</a></label>'
            if row["needs_acceptance"]
            else f'<small class=muted>License: <a href="{html.escape(row["license_url"])}" target=_blank rel=noopener>{html.escape(row["license_name"])}</a></small>'
        )
        vram_note = (
            f' <span class="badge needs">needs about {row["minimum_vram_gb"]:.0f} GB of GPU memory</span>'
            if vram is not None and row["minimum_vram_gb"] > vram
            else ""
        )
        action = (
            "<span class='badge recommended'>Installed</span>"
            + (
                f'<form method=post action=/setup/remove class=inline><input type=hidden name=csrf value="{token}">'
                f'<input type=hidden name=model_id value="{html.escape(row["model_id"])}">'
                "<button class=ghost type=submit>Remove</button></form>"
                if row["role"] != "reviewer"
                else ""
            )
            if installed
            else f'<label><input type=checkbox form=install-form data-bytes={row["missing_bytes"]} '
            f'name=models value="{html.escape(row["model_id"])}"{ticked}> Install</label>'
        )
        return (
            f'<li class=model data-role="{html.escape(row["role"], quote=True)}"><div class=row><div><strong>{html.escape(row["label"])}</strong> '
            f'<span class=muted>· {size}{" · " + html.escape(row["speed_note"]) if row["speed_note"] else ""}</span>{vram_note}'
            f'<p class=muted>{html.escape(row["description"])}</p>{terms}</div><div class=action>{action}</div></div></li>'
        )

    pending = [row for row in rows if not row["installed"]]
    connection = ""
    if connected in CLOUD_REVIEWERS:
        _, variable = CLOUD_REVIEWERS[connected]
        if os.environ.get(variable):
            connection = (f'<p class=good>{_REVIEWER_NAMES[connected]} connected for this session. '
                          f'<a href="/new?reviewer={connected}">Create with this reviewer</a></p>')
    engines = (
        '<section class=setup-section><h2>Reviewer</h2><div class=setup-paths>'
        '<article><h3>LocalDeploy <span class="badge recommended">Recommended for local AI</span></h3>'
        '<p>Manage models and endpoints in one place. Start a vision model, then select LocalDeploy in project options.</p>'
        '<a href="https://github.com/oney-erge/LocalDeploy" target=_blank rel=noopener>LocalDeploy setup</a></article>'
        '<article><h3>Ollama</h3>'
        + ('<p>Install and start Ollama, then download a reviewer below.</p>'
           '<a href="https://ollama.com/download" target=_blank rel=noopener>Download Ollama</a>'
           '<details><summary>Start from a terminal</summary><pre>ollama serve</pre></details>'
           if reviewer_down else '<p>Ollama is connected. Choose a reviewer below.</p>')
        + '</article><article><h3>Cloud API</h3><p>Connect an API key, then select a vision model in project options.</p>'
        f'<form method=post action=/setup/reviewer><input type=hidden name=csrf value="{token}">'
        '<label for=cloud-provider>Provider</label><select id=cloud-provider name=provider>'
        '<option value=openai>OpenAI API</option><option value=anthropic>Claude API</option></select>'
        '<label for=reviewer-key>API key</label>'
        '<input id=reviewer-key type=password name=api_key maxlength=512 required autocomplete=off>'
        '<p class=field-hint>Saved for this Studio session. Review images and briefs go to your provider.</p>'
        '<button class=secondary type=submit>Connect</button></form></article></div>'
        f'{connection}</section>'
    )
    gpu_line = (
        f"{html.escape(hardware.primary.name)} · {vram:.0f} GB of GPU memory"
        if vram is not None and hardware.primary is not None
        else "No supported GPU detected: generation will be slow or unavailable"
    )
    total = sum(row["missing_bytes"] for row in pending)
    ticked_bytes = sum(
        row["missing_bytes"] for row in pending
        if row["model_id"] in recommended and row["reviewer_server_reachable"] is not False
    )
    # The list is not wrapped in the install form: each installed model has its own Remove form, and HTML has no
    # nested forms (a browser drops the inner tag and lets its end tag close the outer one, which left the Download
    # button doing nothing). The install controls point at the form by id instead.
    form = (
        f'<form id=install-form method=post action=/setup/install><input type=hidden name=csrf value="{token}"></form>'
        '<div class=form-grid><div><label for=model-search>Find a model</label>'
        '<input id=model-search type=search placeholder="SDXL, reconstruction, reviewer…"></div>'
        '<div><label for=model-role>Used for</label><select id=model-role><option value="">All</option>'
        '<option value=reviewer>Review</option><option value=concept>Concept images</option>'
        '<option value=geometry>Reconstruction</option><option value=surface>Surface painting</option>'
        '<option value=tool>Tools</option></select></div></div><p id=model-no-results hidden>No matching models.</p>'
        f'<ul class=models>{"".join(row_html(row) for row in rows)}</ul>'
        '<div class=hero-actions><button class=primary type=submit form=install-form>Download selected models</button>'
        '<button class=ghost type=submit form=install-form formaction=/setup/cancel id=cancel-install hidden>Cancel download</button>'
        f'<span class=muted><strong id=selected-size>Selected: {ticked_bytes / 1024**3:.1f} GB</strong> of '
        f'{total / 1024**3:.1f} GB available.</span></div>'
    )
    return (
        '<div class=crumb><a href=/>&larr; Projects</a></div><section class="card hero"><h1>AI setup</h1>'
        f'<p><span class=badge>{gpu_line}</span></p>'
        + (f'<p class=error role=alert>{html.escape(key_error)}</p>' if key_error else '')
        + f'{engines}'
        '<section class=setup-section><h2>Image and 3D models</h2>'
        '<p>ComfyUI runs these models. Select the ones you need below.</p>'
        '<details><summary>Install or start ComfyUI</summary>'
        '<p>Use the Forge launcher for a full local setup.</p>'
        '<pre>Windows    .\\run.ps1 -AiStack sdxl\nLinux/macOS    ./run.sh --ai-stack sdxl</pre>'
        '<p>For an existing ComfyUI install, point the catalog at its models folder with '
        '<code>TEXT2MODEL_FORGE_COMFY_MODELS</code>.</p>'
        f'<p class=muted>Downloading to {html.escape(str(installer.root))}</p>'
        '<a href="https://docs.comfy.org/installation/getting_started" target=_blank rel=noopener>ComfyUI setup</a></details>'
        '</section>'
        '<div id=install-progress class="card progress-panel" aria-live=polite hidden></div>'
        f'{form}</section>'
        '<style>.models{list-style:none;padding:0;display:flex;flex-direction:column;gap:12px}.model{border:1px solid var(--border);border-radius:12px;padding:12px 14px}'
        '.model .row,.files .row{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}.model .action{display:flex;gap:8px;align-items:center}'
        '.bar{height:10px;border-radius:99px;background:var(--surface-sunken,#080c0e);overflow:hidden;margin:6px 0}.bar span{display:block;height:100%;background:var(--accent,#ec6f3d);transition:width .4s}'
        '.files{list-style:none;padding:0}.accept{display:block;margin-top:6px}form.inline{display:inline}.progress-panel pre{max-height:200px;overflow:auto}</style>'
        '<script src="/static/setup.js" defer></script>'
    )


def _doctor_shell() -> str:
    """What /doctor returns immediately, before any check has run.

    The checks themselves are unchanged and still take as long as they take;
    this only stops the browser from showing nothing at all while they do.
    """
    return (
        '<section class="card hero" id=doctor-shell><p class=eyebrow>System</p>'
        '<h1>Is this computer ready?</h1>'
        '<p id=doctor-status class=checking role=status aria-live=polite>Checking hardware, local services, '
        "and every cross-stage assumption&hellip;</p>"
        '<div class="bar indeterminate"><span></span></div>'
        "<p class=muted>Several checks wait on a local service that may not be running, "
        "so this usually takes a few seconds. You can keep using the rest of Studio.</p>"
        "</section>"
        '<script src="/static/doctor.js" defer></script>'
    )


def _doctor() -> str:
    defaults = studio_overrides(resolve_settings(profile="simple"))
    reviewer_url = str(defaults.get("localdeploy_url", "http://127.0.0.1:8000/v1")).rstrip("/")
    comfy_url = str(defaults.get("comfy_url", "http://127.0.0.1:8188")).rstrip("/")
    with ThreadPoolExecutor(max_workers=3) as pool:
        # Each probe blocks for up to two seconds and the worker preflight
        # blocks for longer; run them together so the page is not the sum of
        # every timeout on a machine with nothing running.
        localdeploy_future = pool.submit(_probe, f"{reviewer_url}/models")
        comfy_future = pool.submit(_probe, f"{comfy_url}/system_stats")
        workers_future = pool.submit(_worker_report)
        # The cross-stage assumption checks. Same report `text2model_forge doctor`
        # prints, because a mismatch that only shows up in the CLI is a
        # mismatch the browser user still runs into three stages later.
        preflight_future = pool.submit(_preflight_report)
        localdeploy, localdeploy_detail = localdeploy_future.result()
        comfy, comfy_detail = comfy_future.result()
        workers = workers_future.result()
        hardware, checks, recommendation = preflight_future.result()
    config = load_local_config()
    ready = sum(1 for item in workers if item.get("ready") is True)
    rows = "".join(
        f'<li><strong>{html.escape(str(item["worker_id"]))}</strong> '
        f'<span class="badge{"" if item.get("ready") else " needs"}">'
        f'{"ready" if item.get("ready") else "not ready"}</span> '
        f'<span class=muted>{html.escape(str(item.get("executable") or item.get("health_error") or item.get("declared_lifecycle") or ""))}</span></li>'
        for item in workers
    )
    failed_checks = [check for check in checks if check.status == "fail"]
    issues: list[str] = []
    if not localdeploy:
        issues.append(
            f'<article class=choice-card><h2>Start the reviewer</h2><p>{html.escape(localdeploy_detail)}</p>'
            '<code>.\\run.ps1 -AiStack qwen</code></article>'
        )
    if not comfy:
        issues.append(
            f'<article class=choice-card><h2>Start image generation</h2><p>{html.escape(comfy_detail)}</p>'
            '<code>.\\run.ps1 -AiStack qwen</code></article>'
        )
    if not config:
        issues.append(
            '<article class=choice-card><h2>Create local configuration</h2>'
            '<p>Copy <code>machine.example.toml</code> to <code>config.local.toml</code> and set local paths.</p>'
            '</article>'
        )
    if failed_checks:
        issues.append(
            f'<article class=choice-card><h2>Resolve production assumptions</h2><p>'
            f'{len(failed_checks)} cross-stage check{"s" if len(failed_checks) != 1 else ""} failed. '
            'Setup details are below.</p></article>'
        )
    ready_for_build = not issues and ready == len(workers)
    status_title = "Ready to create" if ready_for_build else "Setup needs attention"
    status_copy = (
        "The required local services and deterministic workers are available."
        if ready_for_build
        else "Resolve the items below before starting a production project. The offline tutorial remains available."
    )
    issue_grid = (
        f'<div class=choice-grid>{"".join(issues)}</div>'
        if issues
        else '<div class="notice success">No blocking setup issue was detected.</div>'
    )
    return (
        '<section class="card hero"><p class=eyebrow>System readiness</p>'
        f'<h1>{html.escape(status_title)}</h1><p class=lede>{html.escape(status_copy)}</p>'
        '<div class=health>'
        f'<span class="{"" if localdeploy else "down"}">AI reviewer ({html.escape(reviewer_url)}): {html.escape(localdeploy_detail)}</span>'
        f'<span class="{"" if comfy else "down"}">ComfyUI ({html.escape(comfy_url)}): {html.escape(comfy_detail)}</span>'
        f'<span class="{"" if config else "down"}">Text2Model Forge config: {"loaded" if config else "missing (copy machine.example.toml to config.local.toml)"}</span>'
        f'<span class="{"" if ready else "down"}">Workers ready: {ready}/{len(workers)}</span>'
        f'<span class="{"" if hardware.detected else "down"}">GPU: '
        f'{html.escape((hardware.primary.name if hardware.primary else "not detected"))}'
        f'{f" · {hardware.vram_total_gb} GB" if hardware.vram_total_gb else ""}</span></div>'
        f'<div class=hero-actions><a class="button primary" href=/new>Create an asset</a>'
        '<a class="button secondary" href=/>Projects</a></div></section>'
        f'<section><div class=section-head><div><p class=eyebrow>Next actions</p>'
        f'<h2>{"Nothing to fix" if not issues else "What to fix"}</h2></div></div>{issue_grid}</section>'
        '<details class="card advanced-drawer"><summary>Technical readiness report</summary>'
        + _preflight_html(hardware, checks, recommendation)
        + '<h2>Deterministic worker preflight</h2>'
        f'<ul class="decisions">{rows or "<li>No worker manifests were found.</li>"}</ul>'
        '</details>'
    )


def _golden_dashboard(store: StudioStore) -> str:
    from .golden import load_corpus
    from text2model_forge.paths import resource_root

    corpus = load_corpus(resource_root() / "golden" / "static-props.json")
    runs_by_description: dict[str, list] = {}
    for run in store.list():
        runs_by_description.setdefault(run.description.strip(), []).append(run)
    cards: list[str] = []
    attempted = completed = 0
    for case in corpus.cases:
        matches = runs_by_description.get(case.prompt.strip(), [])
        run = matches[0] if matches else None
        if run is not None:
            attempted += 1
            completed += int(run.state == "completed")
            progress = _run_progress(run)
            action = f'<a class=button href="/run/{quote(run.run_id)}">Latest project</a>'
            state = html.escape(run.state)
        else:
            progress = 0
            action = f'<a class="button primary" href="/new?prompt={quote(case.prompt)}">Start this case</a>'
            state = "not attempted"
        features = "".join(f"<li>{html.escape(item)}</li>" for item in case.required_features)
        cards.append(
            '<section class="card run-card">'
            f'<h2>{html.escape(case.case_id)}</h2><p><span class=badge>{html.escape(case.category)}</span> '
            f'<span class=badge>{state}</span></p><p>{html.escape(case.prompt)}</p>'
            f'<ul>{features}</ul><div class=progress-label><span>Run progress</span><span>{progress:.0%}</span></div>'
            f'{_progress_bar(progress, label=case.case_id + " corpus progress")}{action}</section>'
        )
    overall = completed / corpus.required_attempts
    return (
        '<section class="card hero"><h1>Live 8 GB static-prop qualification</h1>'
        f'<p>{attempted}/{corpus.required_attempts} attempted; {completed}/{corpus.required_attempts} completed. '
        f'Publication threshold: at least {corpus.minimum_passing_cases} human-reviewed passes after every case is attempted.</p>'
        f'<div class=progress-label><span>Completed live runs</span><span>{overall:.0%}</span></div>'
        f'{_progress_bar(overall, label="Golden corpus completion")} '
        '<p class=muted>Completion alone is not a pass. Export the human assessment report and run '
        '<code>text2model-forge golden evaluate</code>; the evaluator verifies the stored run evidence and fails closed.</p>'
        '</section><div class=grid style="margin-top:16px">' + "".join(cards) + "</div>"
    )
class _StudioHTTPServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        if os.name == "nt":
            # SO_REUSEADDR permits another Windows listener to claim this port.
            # Keep an accidental second launch from taking over requests.
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class StudioServer(NamedTuple):
    """A constructed but not-yet-running Studio server, plus the pieces a
    caller needs to drive or inspect it. Split out of serve() so the HTTP
    layer -- routing, CSRF, form parsing, error rendering -- can be tested
    against a real loopback server instead of only by reading it."""

    server: ThreadingHTTPServer
    store: StudioStore
    coordinator: StudioCoordinator
    csrf: str
    recovered: list[str]

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"


def _ollama_url() -> str:
    """Where the reviewer server lives: the configured URL, or Ollama's own default when nothing is configured yet."""
    configured = str(studio_overrides(resolve_settings(profile="simple")).get("localdeploy_url") or "")
    if not configured or ":8000" in configured or cloud_provider(configured):
        return "http://127.0.0.1:11434"
    return configured.rstrip("/").removesuffix("/v1")


def build_server(
    workspace: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
    allow_non_loopback: bool = False,
    coordinator_factory=None,
    installer_factory=None,
) -> StudioServer:
    """Construct the Studio HTTP server without running it.

    Pass port=0 for an ephemeral port. `coordinator_factory` takes the
    server's own StudioStore and returns a StudioCoordinator, so a test can
    supply fake Qwen/ComfyUI/worker providers. It deliberately receives the
    store rather than accepting a pre-built coordinator: two StudioStore
    instances over one directory hold independent locks, so a coordinator
    built on a different store than the request handlers use would race on
    run.json writes.
    """
    if host not in {"127.0.0.1", "::1", "localhost"} and not allow_non_loopback:
        raise ValueError(
            "Text2Model Forge Studio may bind only to a loopback address unless "
            "allow_non_loopback=True is explicitly set"
        )
    store = StudioStore(workspace)
    csrf = secrets.token_urlsafe(32)
    installer = (installer_factory or (lambda: ModelInstaller(ollama_url=_ollama_url())))()

    class Handler(BaseHTTPRequestHandler):
        def _headers(
            self, status: HTTPStatus, content_type: str, length: int, *,
            immutable: bool = False, model_viewer: bool = False,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "public, max-age=31536000, immutable" if immutable else "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'unsafe-inline'; "
                "form-action 'self'; frame-ancestors 'none'"
                # GLTFLoader fetches embedded image buffers as same-origin blob URLs.
                + ("; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self' blob:" if model_viewer else ""),
            )
            self.end_headers()

        def page(self, title: str, body: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            payload = _page(title, body)
            self._headers(status, "text/html; charset=utf-8", len(payload), model_viewer="<model-viewer " in body)
            self.wfile.write(payload)

        def redirect(self, path: str) -> None:
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", path)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def do_GET(self) -> None:
            try:
                parsed = urlparse(self.path)
                path = parsed.path
                if path == "/":
                    show_archived = parse_qs(parsed.query).get("archived", [""])[0] == "1"
                    self.page(
                        "Text2Model Forge Studio",
                        _dashboard(store, csrf, show_archived=show_archived),
                    )
                elif path == "/programs":
                    from .asset_language.project_pages import index_page

                    self.page("Editable assets", index_page(store, csrf))
                elif path.startswith("/programs/"):
                    from .asset_language.project_pages import detail_page
                    from .asset_language.projects import ProgramProject

                    parts = path.split("/")
                    project_id = unquote(parts[2])
                    project = ProgramProject(store.workspace, project_id)
                    if len(parts) == 3:
                        phase = parse_qs(parsed.query).get("phase", [""])[0]
                        self.page("Editable asset", detail_page(project, project_id, csrf, phase))
                    elif len(parts) == 5 and parts[3] == "glb":
                        payload = project.artifact(parts[4])
                        self._headers(HTTPStatus.OK, "model/gltf-binary", len(payload))
                        self.wfile.write(payload)
                    elif len(parts) == 5 and parts[3] in ("clips", "actions"):
                        in_place = parse_qs(parsed.query).get("in_place", [""])[0] == "1"
                        data, report = project.actions(parts[4], in_place=in_place)
                        if parts[3] == "clips":
                            self._headers(HTTPStatus.OK, "model/gltf-binary", len(data))
                            self.wfile.write(data)
                        else:
                            import io
                            import zipfile

                            buffer = io.BytesIO()
                            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                                archive.writestr("asset.glb", data)
                                archive.writestr("actions.json", json.dumps(report, indent=2))
                            payload = buffer.getvalue()
                            self._headers(HTTPStatus.OK, "application/zip", len(payload))
                            self.wfile.write(payload)
                    else:
                        raise ValueError("unknown editable asset page")
                elif path == "/new":
                    query = parse_qs(parsed.query)
                    provider = query.get("reviewer", [""])[0]
                    if provider not in _REVIEWER_NAMES:
                        raise ValueError("Unknown reviewer provider.")
                    self.page("New project", _new_form(csrf, query.get("prompt", [""])[0], provider))
                elif path == "/golden":
                    self.page("Golden corpus", _golden_dashboard(store))
                elif path == "/doctor":
                    self.page("System", _doctor_shell())
                elif path == "/favicon.ico":
                    self._headers(HTTPStatus.OK, "image/svg+xml", len(_FAVICON))
                    self.wfile.write(_FAVICON)
                elif path.startswith("/run/") and path.endswith("/report"):
                    from .run_report import build_run_report

                    run_id = unquote(path.split("/")[2])
                    payload = build_run_report(
                        store.load(run_id), lambda relative: _artifact_url(run_id, relative)
                    ).encode("utf-8")
                    self._headers(HTTPStatus.OK, "text/html; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path.startswith("/run/") and path.endswith("/reviewer"):
                    run_id = unquote(path.split("/")[2])
                    selected = parse_qs(parsed.query).get("call", [""])[0]
                    self.page("Reviewer workflow", reviewer_workflow(store.load(run_id), store.run_root(run_id), selected))
                elif path.startswith("/run/"):
                    parts = path.split("/")
                    if len(parts) >= 5 and parts[3] == "stage":
                        run_id = unquote(parts[2])
                        stage_id = unquote(parts[4])
                        self.page("Stage detail", _stage_page(store, run_id, stage_id))
                    else:
                        run_id = unquote(parts[2])
                        self.page("Production run", _run_page(store, coordinator, run_id, csrf))
                elif path == "/static/studio.js":
                    payload = STUDIO_JS.encode("utf-8")
                    self._headers(HTTPStatus.OK, "text/javascript; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path == "/static/model-viewer-4.4.0.min.js":
                    payload = (resource_root() / "static" / "model-viewer-4.4.0.min.js").read_bytes()
                    self._headers(HTTPStatus.OK, "text/javascript; charset=utf-8", len(payload), immutable=True)
                    self.wfile.write(payload)
                elif path == "/static/active-runs.js":
                    payload = ACTIVE_RUNS_JS.encode("utf-8")
                    self._headers(HTTPStatus.OK, "text/javascript; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path == "/static/doctor.js":
                    payload = DOCTOR_JS.encode("utf-8")
                    self._headers(HTTPStatus.OK, "text/javascript; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path == "/api/doctor":
                    payload = _doctor().encode("utf-8")
                    self._headers(HTTPStatus.OK, "text/html; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path in {"/api/setup/options", "/api/v1/system/setup-options"}:
                    query = parse_qs(parsed.query)
                    profile = query.get("profile", ["simple"])[0]
                    if profile not in _available_profiles():
                        raise ValueError(f"unknown configuration profile: {profile}")
                    payload = json.dumps(_setup_options(profile, query.get("reviewer", [""])[0])).encode("utf-8")
                    self._headers(HTTPStatus.OK, "application/json; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path == "/api/active-runs":
                    payload = json.dumps(_active_runs_payload(store)).encode("utf-8")
                    self._headers(HTTPStatus.OK, "application/json; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path == "/setup":
                    connected = parse_qs(parsed.query).get("connected", [""])[0]
                    self.page("AI setup", _setup_page(installer, csrf, connected))
                elif path == "/static/setup.js":
                    payload = SETUP_JS.encode("utf-8")
                    self._headers(HTTPStatus.OK, "text/javascript; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path == "/api/setup/progress":
                    payload = json.dumps(installer.snapshot()).encode("utf-8")
                    self._headers(HTTPStatus.OK, "application/json; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path == "/api/setup/models":
                    import sys as _sys

                    hardware = detect_hardware()
                    platform = {"win32": "windows", "darwin": "darwin"}.get(_sys.platform, "linux")
                    payload = json.dumps(
                        {
                            "platform": platform,
                            "gpu_memory_gb": hardware.vram_total_gb,
                            "recommended": recommended_models(hardware.vram_total_gb),
                            "models": installer.overview(platform),
                        }
                    ).encode("utf-8")
                    self._headers(HTTPStatus.OK, "application/json; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path == "/api/v1/judge-agreement":
                    from .agreement import agreement_report

                    payload = json.dumps(agreement_report(store.list()), indent=2).encode("utf-8")
                    self._headers(HTTPStatus.OK, "application/json; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path == "/api/v1/projects":
                    payload = json.dumps(
                        [
                            {
                                "run_id": run.run_id,
                                "title": run.title,
                                "state": run.state,
                                "run_mode": run.run_mode,
                                "current_stage": run.current_stage,
                                "progress": _run_progress(run),
                                "updated_at": run.updated_at.isoformat(),
                            }
                            for run in application.list_projects(include_archived=True)
                        ],
                        indent=2,
                    ).encode("utf-8")
                    self._headers(HTTPStatus.OK, "application/json; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path.startswith("/api/v1/projects/"):
                    remainder = path.removeprefix("/api/v1/projects/")
                    if remainder.endswith("/events"):
                        run_id = unquote(remainder[: -len("/events")].rstrip("/"))
                        application.get_project(run_id)
                        payload = json.dumps(store.read_events(run_id), indent=2).encode("utf-8")
                    else:
                        run_id = unquote(remainder.rstrip("/"))
                        payload = application.get_project(run_id).model_dump_json(indent=2).encode("utf-8")
                    self._headers(HTTPStatus.OK, "application/json; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path.startswith("/api/run/"):
                    run_id = unquote(path.split("/", 3)[3])
                    payload = store.load(run_id).model_dump_json(indent=2).encode("utf-8")
                    self._headers(HTTPStatus.OK, "application/json; charset=utf-8", len(payload))
                    self.wfile.write(payload)
                elif path.startswith("/artifact/"):
                    parts = path.split("/", 3)
                    if len(parts) != 4:
                        raise FileNotFoundError("artifact path is incomplete")
                    run_id = unquote(parts[2])
                    relative = unquote(parts[3])
                    target = store.artifact_path(run_id, relative)
                    payload = target.read_bytes()
                    content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                    self._headers(HTTPStatus.OK, content_type, len(payload))
                    self.wfile.write(payload)
                else:
                    self.page("Not found", "<h1>Not found</h1>", HTTPStatus.NOT_FOUND)
            except (FileNotFoundError, ValueError) as exc:
                self.page("Not found", f'<section class=card><h1 class=error>Error</h1><pre>{html.escape(str(exc))}</pre></section>', HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                path = urlparse(self.path).path
                # A file upload cannot go through _form(): that parser reads
                # the whole body as one urlencoded blob and would consume it
                # from the socket before this branch got a chance to. Every
                # other route's body is small and urlencoded, so this is the
                # only path that needs to read the request itself.
                if path.startswith("/run/") and path.endswith("/upload-image"):
                    run_id = unquote(path.split("/")[2])
                    fields = _multipart_form(self, max_bytes=21 * 1024 * 1024)
                    if not secrets.compare_digest(str(fields.get("csrf", "")), csrf):
                        raise ValueError("invalid form token")
                    upload = fields.get("image")
                    if not isinstance(upload, tuple) or not upload[0]:
                        raise ValueError("choose an image file to upload")
                    filename, data = upload
                    if not coordinator.submit_manual_image_upload(run_id, data, filename):
                        raise ValueError("another Studio job is already running for this asset")
                    self.redirect("/run/" + quote(run_id))
                    return
                source_upload: tuple[str, bytes] | None = None
                lists: dict[str, list[str]] = {}
                if path == "/runs" and self.headers.get("Content-Type", "").startswith("multipart/form-data"):
                    fields = _multipart_form(self, max_bytes=21 * 1024 * 1024)
                    chosen = fields.pop("source_image", None)
                    if isinstance(chosen, tuple) and chosen[0] and chosen[1]:
                        source_upload = chosen
                    values = {key: value for key, value in fields.items() if isinstance(value, str)}
                else:
                    lists = _form_lists(self)
                    values = {key: items[-1] for key, items in lists.items()}
                if not secrets.compare_digest(values.get("csrf", ""), csrf):
                    raise ValueError("invalid form token")
                if path == "/programs":
                    from .asset_language.project_pages import create

                    self.redirect("/programs/" + quote(create(store, values)))
                elif path.startswith("/programs/"):
                    from .asset_language.project_pages import mutate
                    from .asset_language.projects import ProgramProject

                    parts = path.split("/")
                    if len(parts) != 4:
                        raise ValueError("unknown editable asset operation")
                    project_id = unquote(parts[2])
                    mutate(ProgramProject(store.workspace, project_id), parts[3], values)
                    self.redirect("/programs/" + quote(project_id))
                elif path == "/demo":
                    run_id = "tutorial-" + _slug().removeprefix("asset-")
                    application.create_tutorial(run_id)
                    self.redirect("/run/" + quote(run_id))
                elif path == "/setup/reviewer":
                    if host not in {"127.0.0.1", "::1", "localhost"}:
                        raise ValueError("Set the provider API key in the environment for a shared Studio server.")
                    provider = values.get("provider", "")
                    try:
                        connect_cloud(provider, values.get("api_key", "").strip())
                    except ValueError as exc:
                        self.page("AI setup", _setup_page(installer, csrf, key_error=str(exc)), HTTPStatus.BAD_REQUEST)
                        return
                    self.redirect("/setup?connected=" + quote(provider))
                elif path == "/runs":
                    description = values.get("description", "").strip()
                    held = None
                    if source_upload is None and values.get("pending_image", "").strip():
                        held = _held_picture(store.workspace, values["pending_image"].strip())
                        source_upload = (held.name, held.read_bytes())
                    image_extension = _picture_extension(source_upload[1]) if source_upload is not None else ""
                    if not description and source_upload is not None:
                        description = DEFAULT_IMAGE_BRIEF
                    if len(description) < 20:
                        raise ValueError("description must contain at least 20 characters")
                    if len(description) > 12000:
                        raise ValueError("description must contain no more than 12000 characters")
                    intended_use = values.get("intended_use", "").strip()
                    allowed_uses = {
                        "",
                        "Game-ready asset",
                        "Animation or cinematic",
                        "Visualization or prototype",
                        "Research or evaluation",
                    }
                    if intended_use not in allowed_uses:
                        raise ValueError("unknown intended use")
                    must_have = values.get("must_have_features", "").strip()
                    if len(must_have) > 1000:
                        raise ValueError("must-have features must contain no more than 1000 characters")
                    profile = values.get("profile", "simple").strip() or "simple"
                    # resolve_settings() turns this straight into a
                    # profiles/<name>.toml path, so accept only a profile the
                    # selector actually offers rather than any string a form
                    # post happens to carry.
                    if profile not in _available_profiles():
                        raise ValueError(f"unknown configuration profile: {profile}")
                    overrides = {
                        **_new_run_overrides(values, profile),
                        "profile": profile,
                        "intended_use": intended_use or None,
                        "must_have_features": must_have or None,
                    }
                    # Refuse before creating anything. A run started without
                    # its reviewer dies on D0's first call and leaves a
                    # permanently failed run behind that never produced a
                    # single piece of evidence -- the failure the user hits
                    # is not the pipeline's, it is a setup step nobody was
                    # told about. Say so here, keep their description, and
                    # create nothing.
                    missing = coordinator.missing_services(overrides)
                    if missing:
                        pending_image = held.name if held is not None else (
                            _hold_picture(store.workspace, source_upload[1], image_extension)
                            if source_upload is not None else ""
                        )
                        self.page(
                            "Finish AI setup",
                            _services_needed(
                                missing,
                                description,
                                profile,
                                csrf,
                                intended_use=intended_use,
                                must_have_features=must_have,
                                generation_options={
                                    key: values[key] for key in (
                                        "autonomy", "optimizer",
                                        "concept_backend", "spec_strategy", "device_policy", "checkpoint",
                                        "model", "concept_steps", "concept_cfg", "concept_candidates",
                                        "reviewer_provider", "model_parameters", "surface_backend", "delivery_mode", "texture_size",
                                    ) if values.get(key, "").strip()
                                },
                                pending_image=pending_image,
                            ),
                        )
                        return
                    run_id = _slug()
                    if source_upload is not None:
                        # The picture was validated above; store it inside the run and only then start the run, so
                        # D0 and D1 can rely on it being there.
                        image_bytes = source_upload[1]
                        overrides["source_image"] = f"source/reference{image_extension}"
                        project = application.create_project(run_id, description, overrides, start=False)
                        target = store.run_root(run_id) / "source" / f"reference{image_extension}"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(image_bytes)
                        if held is not None:
                            held.unlink(missing_ok=True)
                        application.resume(run_id)
                    else:
                        application.create_project(run_id, description, overrides)
                    self.redirect("/run/" + quote(run_id))
                elif path.startswith("/run/") and path.endswith("/decision"):
                    run_id = unquote(path.split("/")[2])
                    overrides_raw = values.get("overrides", "").strip()
                    overrides = None
                    if overrides_raw:
                        try:
                            overrides = json.loads(overrides_raw)
                        except json.JSONDecodeError as exc:
                            raise ValueError(
                                f"Overrides must be valid JSON (for example {{\"seed\": 42}}): {exc.msg}"
                            ) from exc
                        if not isinstance(overrides, dict):
                            raise ValueError(
                                'Overrides must be a JSON object, for example {"seed": 42}.'
                            )
                    application.decide(
                        run_id,
                        values["stage_id"],
                        values["decision"],
                        values.get("comment", ""),
                        values.get("selected_evidence_id") or None,
                        overrides=overrides,
                        target_stage_id=values.get("target_stage_id") or None,
                        assisted_by_review_id=values.get("assisted_by_review_id") or None,
                    )
                    self.redirect("/run/" + quote(run_id))
                elif path.startswith("/run/") and path.endswith("/qwen-image"):
                    run_id = unquote(path.split("/")[2])
                    prompt = values.get("prompt", "").strip()
                    raw_seed = values.get("seed", "").strip()
                    try:
                        seed = int(raw_seed) if raw_seed else None
                    except ValueError as exc:
                        raise ValueError("seed must be a whole non-negative number") from exc
                    if not coordinator.submit_manual_qwen_image(run_id, prompt, seed=seed):
                        raise ValueError("another Studio job is already running for this asset")
                    self.redirect("/run/" + quote(run_id))
                elif path.startswith("/run/") and path.endswith("/stop"):
                    run_id = unquote(path.split("/")[2])
                    accepted, message = coordinator.stop(run_id)
                    if not accepted:
                        raise ValueError(message)
                    self.redirect("/run/" + quote(run_id))
                elif path.startswith("/run/") and path.endswith("/gpu-free"):
                    run_id = unquote(path.split("/")[2])
                    released, message = coordinator.release_comfy_memory(run_id)
                    if not released:
                        raise ValueError(message)
                    self.redirect("/run/" + quote(run_id))
                elif path.startswith("/run/") and path.endswith("/resume"):
                    run_id = unquote(path.split("/")[2])
                    application.resume(run_id)
                    self.redirect("/run/" + quote(run_id))
                elif path.startswith("/run/") and path.endswith("/archive"):
                    run_id = unquote(path.split("/")[2])
                    application.set_archived(run_id, True)
                    self.redirect("/")
                elif path == "/setup/install":
                    selected = lists.get("models", [])
                    if not selected:
                        raise ValueError("tick at least one model to download")
                    installer.start(selected, accepted=set(lists.get("accept", [])))
                    self.redirect("/setup")
                elif path == "/setup/cancel":
                    installer.cancel()
                    self.redirect("/setup")
                elif path == "/setup/remove":
                    freed = installer.remove(values.get("model_id", ""))
                    print(f"Text2Model Forge Studio removed {values.get('model_id')} ({freed / 1024**3:.2f} GB)")
                    self.redirect("/setup")
                elif path.startswith("/run/") and path.endswith("/confirm-release"):
                    run_id = unquote(path.split("/")[2])
                    store.confirm_release(run_id, values.get("confirmed_by", ""), "Confirmed in Studio.")
                    self.redirect("/run/" + quote(run_id))
                elif path.startswith("/run/") and path.endswith("/unarchive"):
                    run_id = unquote(path.split("/")[2])
                    application.set_archived(run_id, False)
                    self.redirect("/run/" + quote(run_id))
                else:
                    self.page("Not found", "<h1>Not found</h1>", HTTPStatus.NOT_FOUND)
            except StudioConflictError as exc:
                self.page(
                    "Project changed",
                    '<section class=card><h1>Reload before applying that decision</h1>'
                    f'<p>{html.escape(str(exc))}</p><a class="button primary" href="{html.escape(self.path, quote=True)}">'
                    'Reload project</a></section>',
                    HTTPStatus.CONFLICT,
                )
            except (KeyError, OSError, ValueError, RuntimeError) as exc:
                self.page(
                    "Text2Model Forge Studio error",
                    f'<section class=card><h1 class=error>Could not apply that action</h1><pre>{html.escape(str(exc))}</pre><a class=button href="/">Back to runs</a></section>',
                    HTTPStatus.BAD_REQUEST,
                )

        def log_message(self, format: str, *args: Any) -> None:
            print(f"Text2Model Forge Studio {self.address_string()}: {format % args}")

    server = _StudioHTTPServer((host, port), Handler)
    coordinator = None
    try:
        coordinator = (coordinator_factory or StudioCoordinator)(store)
        application = StudioApplication(store, coordinator)
        recovered = store.recover_interrupted_runs()
    except BaseException:
        try:
            if coordinator is not None:
                coordinator.close()
        finally:
            server.server_close()
        raise
    return StudioServer(
        server=server,
        store=store,
        coordinator=coordinator,
        csrf=csrf,
        recovered=recovered,
    )


def serve(
    workspace: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
    open_browser: bool = False,
    allow_non_loopback: bool = False,
) -> None:
    studio = build_server(
        workspace,
        host=host,
        port=port,
        allow_non_loopback=allow_non_loopback,
    )
    if studio.recovered:
        print(f"Text2Model Forge Studio recovered interrupted runs: {', '.join(studio.recovered)}")
    print(f"Text2Model Forge Studio: {studio.url}")
    if open_browser:
        webbrowser.open(studio.url + "/new")
    try:
        studio.server.serve_forever()
    finally:
        studio.coordinator.close()
        studio.server.server_close()
