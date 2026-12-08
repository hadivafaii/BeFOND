/* FOND explorer: the same browser application runs live and in a frozen HTML export. */
(() => {
  "use strict";
  const Data = window.FondExplorerData;
  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const exact = (v) => (finite(v) ? String(v) : "Not logged");
  const fmt = (v) =>
    !finite(v)
      ? "—"
      : Math.abs(v) >= 100000
        ? v.toLocaleString("en-US", {
            maximumFractionDigits: 2,
          })
        : Number(v.toPrecision(6)).toLocaleString("en-US", {
            maximumFractionDigits: 7,
          });
  const compact = (v) =>
    !finite(v)
      ? "unknown"
      : Intl.NumberFormat("en", {
          notation: "compact",
          maximumFractionDigits: 2,
        }).format(v);
  const short = (s, n = 44) =>
    String(s || "").length > n
      ? `${String(s).slice(0, n - 1)}…`
      : String(s || "");
  const canonical = (value) =>
    JSON.stringify(value, function (k, v) {
      return v && !Array.isArray(v) && typeof v === "object"
        ? Object.keys(v)
            .sort()
            .reduce((a, key) => {
              a[key] = v[key];
              return a;
            }, {})
        : v;
    });
  const colors = Data.wandbColors;
  const offline = Boolean(window.EXPLORER_SNAPSHOT);
  let snapshot = window.EXPLORER_SNAPSHOT || null;
  const defaults = {
    selected: [],
    tab: "overview",
    reference: "",
    depthMode: "longest",
    depths: [],
    readout: "all",
    axis: "tokens",
    metrics: [],
    overviewMetrics: [],
    metricsCustomized: false,
    overviewMetricsCustomized: false,
    runNameMode: "concise",
    runStyles: {},
    inferenceMetric: "",
    sweepAxis: "inference_steps",
    scatterX: "",
    scatterY: "",
    scatterColor: "run",
    datasetFamily: "sae_probes",
    datasetMetric: "",
    checkpoints: {},
    project: $("project").value,
  };
  const state = {
    ...structuredClone(defaults),
    ...(window.EXPLORER_VIEW || {}),
    ...Data.normalizeDepthSelection(window.EXPLORER_VIEW || {}),
  };
  delete state.depth;
  let catalog = [],
    catalogProject = "",
    catalogOffset = 0,
    hasMore = false,
    busy = false,
    renderVersion = 0;
  let runInputTimer,
    pendingRunInput = false;
  let compareSource = "training",
    compareMode = "differences",
    metricCatalog = [],
    conciseLabels = {},
    zoom = state.zoom || {};
  for (const key of ["metrics", "overviewMetrics"]) {
    if (
      window.EXPLORER_VIEW?.[key]?.length &&
      !(key + "Customized" in window.EXPLORER_VIEW)
    )
      state[key + "Customized"] = true;
  }
  const plotConfig = {
    responsive: true,
    displaylogo: false,
    scrollZoom: true,
    modeBarButtonsToRemove: ["lasso2d", "select2d", "toImage"],
    doubleClick: "reset",
  };
  const activeRuns = () =>
    (snapshot?.runs || []).filter((r) => state.selected.includes(r.path));
  const runFor = (path) =>
    snapshot?.runs?.find((r) => r.path === path) ||
    catalog.find((r) => r.path === path) || {
      path,
      id: path?.split("/").pop(),
      name: path,
    };
  const originalRunName = (path) =>
    runFor(path).name || runFor(path).id || path;
  const runName = (path) =>
    state.runNameMode === "concise"
      ? conciseLabels[path]?.label || originalRunName(path)
      : originalRunName(path);
  const runTitle = (path) =>
    originalRunName(path) +
    (conciseLabels[path]?.full ? "\n" + conciseLabels[path].full : "");
  const runStyle = (path, dash) => Data.runStyle(runFor(path), state.runStyles[path], dash);
  const color = (path) => runStyle(path).color;
  const evalDepth = (e) => e.settings?.inference_steps;
  const allEvals = () =>
    (snapshot?.evaluations || []).filter((e) =>
      state.selected.includes(e.source_run),
    );
  const selectedEvals = () => {
    const evaluations = allEvals();
    const depths = new Set(Data.selectedDepths(evaluations, state));
    return evaluations.filter(
      (e) =>
        depths.has(Data.depthValue(e)) &&
        (state.readout === "all" ||
          String(e.settings?.readout ?? "unlogged") === state.readout),
    );
  };
  const familyOf = (key) =>
    key
      .replace(/^[TE]:/, "")
      .split("/")[0]
      .replace(/_detailed$/, "");
  const metricKey = (id) => id.slice(2);
  const metricLabel = (id) =>
    `${id.startsWith("T:") ? "Training" : "Benchmark"} · ${metricKey(id)}`;
  const metricShort = (id) =>
    ({
      "E:sae_probes/sae_top1_acc": "Top-1 accuracy",
      "E:sae_probes/sae_top5_acc": "Top-5 accuracy",
      "E:ravel/disentanglement_score": "RAVEL",
      "T:eval/r2": "R²",
      "T:eval/l0": "L₀",
      "T:eval/exact_free_energy": "Exact free energy",
    })[id] ||
    metricKey(id)
      .replace(/^(sae_probes|eval)\//, "")
      .replace(/_/g, " ");
  const option = (value, label, selected) =>
    `<option value="${esc(value)}"${String(value) === String(selected) ? " selected" : ""}>${esc(label)}</option>`;
  const fieldSelect = (label, id, entries, value) =>
    `<label class="field">${esc(label)}<select id="${id}">${entries.map(([v, l]) => option(v, l, value)).join("")}</select></label>`;
  const metricInput = (label, id, value) =>
    `<label class="field metric-input">${esc(label)}<input id="${id}" list="metric-options" value="${esc(value ? metricLabel(value) : "")}" placeholder="Search any numeric metric…" autocomplete="off"></label>`;
  const empty = (title, message) =>
    `<div class="empty-state"><strong>${esc(title)}</strong>${esc(message)}</div>`;
  const metricFromInput = (value) =>
    metricCatalog
      .find((m) => metricLabel(m) === value || m === value)
      ?.toString();
  const wbLink = (path) =>
    `https://wandb.ai/${path.split("/").map(encodeURIComponent).slice(0, 2).join("/")}/runs/${encodeURIComponent(path.split("/").pop())}`;
  const statusPills = (e) =>
    Object.entries(e.statuses || {})
      .map(
        ([k, v]) =>
          `<span class="status-pill ${esc(
            String(v)
              .toLowerCase()
              .replace(/[^a-z]/g, ""),
          )}" title="${esc(k)}: ${esc(v)}">${esc(k)} · ${esc(v)}</span>`,
      )
      .join("") ||
    `<span class="status-pill">${esc(e.state || "unknown")}</span>`;
  const evalVariant = (e) =>
    `T=${evalDepth(e) ?? "?"} · ${e.settings?.readout ?? "readout unlogged"}`;
  const proto = (e, key) => e.protocols?.[familyOf(key)] || "unrecorded";
  const parameterSignature = (e, omit = "") =>
    canonical(
      Object.fromEntries(
        Object.entries(e.settings || {}).filter(([k]) => k !== omit),
      ),
    );

  function notice(message, kind = "") {
    $("notice").className = `notice ${kind}`;
    $("notice").innerHTML =
      `<button aria-label="Dismiss notice">×</button>${esc(message)}`;
    $("notice").hidden = false;
    $("notice").querySelector("button").onclick = () =>
      ($("notice").hidden = true);
  }

  function updateActionAvailability() {
    const hasRuns = Boolean(activeRuns().length);
    const hasUnloaded = state.selected.some(
      (path) => !snapshot?.runs.some((run) => run.path === path),
    );
    $("browse").disabled = busy || offline;
    $("load").disabled = busy || !state.selected.length;
    $("refresh").disabled = busy || offline || !hasRuns;
    $("export").disabled = busy || !hasRuns || hasUnloaded;
    $("compare").disabled = busy || !hasRuns;
    $("save-view").disabled = busy || !hasRuns;
    $("saved-views").disabled = busy;
    $("project").disabled = busy;
    $("eval-projects").disabled = busy;
    $("clear-selection").disabled = busy || !state.selected.length;
    $("load-more").disabled = busy;
    const detailButton = $("fetch-details");
    if (detailButton)
      detailButton.disabled =
        busy ||
        offline ||
        !selectedEvals()
          .filter(atCheckpoint)
          .some(
            (e) =>
              e.protocols?.[state.datasetFamily] &&
              !snapshot.details?.[`${e.path}::${state.datasetFamily}`],
          );
    document
      .querySelectorAll('#run-list input[type="checkbox"], [data-remove-run]')
      .forEach((element) => {
        element.disabled = busy;
      });
  }

  function setBusy(value, message = "Loading…") {
    busy = value;
    $("busy").hidden = !value;
    $("busy-message").textContent = message;
    updateActionAvailability();
    if (!value && pendingRunInput) setTimeout(() => {
      if (pendingRunInput && !busy) void addTypedRuns();
    }, 0);
  }

  async function api(url, data) {
    const response = await fetch(
      url,
      data
        ? {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
            },
            body: JSON.stringify(data),
          }
        : {},
    );
    if (!response.ok) {
      let message;
      try {
        const error = await response.json();
        message = error.error || error.message;
      } catch (_) {
        message = response.statusText;
      }
      throw Error(message || `Request failed (${response.status})`);
    }
    return response;
  }

  function flatten(value, prefix = "", result = {}) {
    if (value && typeof value === "object" && !Array.isArray(value))
      for (const [key, v] of Object.entries(value))
        flatten(v, prefix ? `${prefix}/${key}` : key, result);
    else result[prefix] = value;
    return result;
  }

  function savedViews() {
    try {
      return JSON.parse(
        localStorage.getItem("fond-explorer-comparisons") || "{}",
      );
    } catch (_) {
      return {};
    }
  }

  function renderSaved() {
    $("saved-views").innerHTML =
      option("", "Choose a saved comparison…", "") +
      Object.keys(savedViews())
        .sort()
        .map((name) => option(name, name, ""))
        .join("");
  }

  function saveView(name) {
    try {
      const views = savedViews();
      views[name] = {
        ...state,
        zoom,
        project: $("project").value,
        evalProjects: $("eval-projects").value,
      };
      localStorage.setItem("fond-explorer-comparisons", JSON.stringify(views));
      renderSaved();
      notice(`Saved “${name}” in this browser.`, "success");
    } catch (_) {
      notice(
        "Browser storage is unavailable. Use Export HTML to preserve this comparison.",
        "error",
      );
    }
  }

  function renderCatalog() {
    const term = $("search").value.trim().toLowerCase(),
      tag = $("tag-filter").value.trim().toLowerCase(),
      date = $("date-filter").value;
    const config = $("config-filter").value.trim(),
      equal = config.indexOf("="),
      ck = (equal < 0 ? config : config.slice(0, equal)).trim().toLowerCase(),
      cv = equal < 0 ? null : config.slice(equal + 1).trim();
    const { paths } = Data.parseRunInput($("search").value, $("project").value);
    const terms = term.split(/[,\r\n]+/).map((part) => part.trim()).filter(Boolean);
    const visible = catalog.filter(
      (r) =>
        paths.includes(r.path) ||
        ((!term ||
            terms.some((part) => `${r.name} ${r.id} ${(r.tags || []).join(" ")}`
              .toLowerCase().includes(part))) &&
          (!tag || (r.tags || []).some((t) => t.toLowerCase().includes(tag))) &&
          (!date || (r.created_at || "").slice(0, 10) >= date) &&
          (!ck ||
            Object.entries(flatten(r.config)).some(
              ([k, v]) =>
                k.toLowerCase().includes(ck) && (cv === null || String(v) === cv),
            ))),
    );
    $("catalog-count").textContent = catalog.length;
    $("visible-count").textContent =
      `${visible.length} shown · ${state.selected.length} selected`;
    $("run-list").innerHTML =
      visible
        .map((r) => {
          const runColor = Data.wandbColor(r);
          const colorTitle = r.state === "unloaded"
            ? `Preview color ${runColor}; load run for W&B metadata`
            : `${r.display_color === runColor ? "W&B workspace color" : "W&B default color"}: ${runColor}`;
          return `<label class="run-option ${state.selected.includes(r.path) ? "selected" : ""}"><input type="checkbox" value="${esc(r.path)}" ${state.selected.includes(r.path) ? "checked" : ""}><span class="run-option-body"><span class="run-name-row"><span class="catalog-color" role="img" aria-label="${esc(colorTitle)}" title="${esc(colorTitle)}" style="background:${esc(runColor)}"></span><span class="run-name">${esc(r.name || r.id)}</span></span><span class="run-sub"><span class="mono">${esc(r.id)}</span><span class="run-state ${esc(r.state)}">${esc(r.state || "unknown")}</span>${r.created_at ? `<span>${esc(r.created_at.slice(0, 10))}</span>` : ""}</span>${(
              r.tags || []
            )
              .slice(0, 2)
              .map((t) => `<span class="run-tag">${esc(t)}</span>`)
              .join(" ")}</span></label>`;
        })
        .join("") ||
      `<div class="sidebar-empty">${catalog.length ? "No runs match these filters." : "Browse a project to find your training runs."}</div>`;
    $("selection-count").textContent = state.selected.length;
    $("load-more").hidden = offline || !hasMore;
    updateActionAvailability();
  }
  async function browse(append = false) {
    if (offline || busy) return;
    const project = $("project").value.trim();
    if (!project) return;
    if (append && project !== catalogProject) append = false;
    setBusy(true, "Finding training runs on W&B…");
    try {
      const data = await (
        await api(
          `/api/runs?${new URLSearchParams({ project, limit: 50, offset: append ? catalogOffset : 0, refresh: 1 })}`,
        )
      ).json();
      catalog = append
        ? [
            ...catalog,
            ...data.runs.filter((r) => !catalog.some((c) => c.path === r.path)),
          ]
        : data.runs;
      catalogOffset = append
        ? catalogOffset + data.runs.length
        : data.runs.length;
      hasMore = data.has_more;
      catalogProject = project;
      state.project = project;
      renderCatalog();
    } catch (error) {
      notice(error.message, "error");
    } finally {
      setBusy(false);
    }
  }
  async function loadRuns(refresh = false, showComparison = true) {
    if (busy || !state.selected.length) return;
    if (offline) {
      renderWorkspace();
      return true;
    }
    setBusy(
      true,
      refresh
        ? "Refreshing runs, checkpoint evaluations and complete histories…"
        : "Loading runs, checkpoint evaluations and complete histories…",
    );
    try {
      const projects = $("eval-projects")
        .value.split(/[,\n]/)
        .map((s) => s.trim())
        .filter(Boolean);
      const data = await (
        await api("/api/load", {
          runs: state.selected,
          ...(projects.length
            ? {
                eval_projects: projects,
              }
            : {}),
          refresh,
        })
      ).json();
      if (snapshot?.details && !refresh) {
        const paths = new Set(data.evaluations.map((e) => e.path));
        data.details = Object.fromEntries(
          Object.entries(snapshot.details).filter(([key]) =>
            paths.has(key.split("::")[0]),
          ),
        );
      }
      snapshot = data;
      const paths = new Set(data.runs.map((r) => r.path));
      state.selected = data.runs.map((r) => r.path);
      if (!paths.has(state.reference))
        state.reference = state.selected[0] || "";
      for (const run of data.runs) {
        const i = catalog.findIndex((r) => r.path === run.path);
        if (i < 0) catalog.unshift(run);
        else catalog[i] = run;
      }
      initializeMetrics();
      renderCatalog();
      renderWorkspace();
      if (showComparison && !$("compare-dialog").open && activeRuns().length === 2 && !refresh) {
        compareMode = "differences";
        compareSource = "training";
        renderComparison();
        $("compare-dialog").showModal();
      }
      return true;
    } catch (error) {
      notice(error.message, "error");
      return false;
    } finally {
      setBusy(false);
    }
  }

  function cancelRunInput() {
    clearTimeout(runInputTimer);
    pendingRunInput = false;
  }

  function scheduleRunInput() {
    cancelRunInput();
    runInputTimer = setTimeout(() => {
      pendingRunInput = true;
      void addTypedRuns();
    }, 650);
  }

  async function addTypedRuns() {
    if (busy) return;
    pendingRunInput = false;
    state.project = $("project").value.trim();
    const input = $("search").value;
    const parsed = Data.parseRunInput(input, $("project").value);
    const paths = parsed.paths.filter((path) =>
      !state.selected.includes(path) || !snapshot?.runs.some((run) => run.path === path),
    );
    if (!paths.length) return;
    const previous = [...state.selected];
    const available = offline ? paths.filter((path) => snapshot.runs.some((run) => run.path === path)) : paths;
    if (offline && available.length !== paths.length)
      notice("Some runs are outside this HTML snapshot. Add them in the live explorer.", "error");
    if (!available.length) return;
    state.selected = [...new Set([...state.selected, ...available])];
    for (const path of available) {
      if (!catalog.some((run) => run.path === path)) catalog.unshift({
        path, id: path.split("/").pop(), name: path,
        state: "unloaded", config: {}, tags: [],
      });
    }
    renderCatalog();
    const loaded = await loadRuns(false, false);
    if (!loaded) state.selected = previous;
    catalog = catalog.filter((run) => run.state !== "unloaded" || !available.includes(run.path));
    // Evaluation URLs can resolve to their parent training run. Keep it visible.
    if (loaded && $("search").value === input && !parsed.paths.some((path) => state.selected.includes(path)))
      $("search").value = "";
    renderCatalog();
    if (!loaded && snapshot) renderWorkspace();
    if (loaded) {
      const skipped = (snapshot.warnings || []).filter((warning) => warning.startsWith("Skipped "));
      if (parsed.invalid.length) skipped.push(`Unrecognized run IDs or URLs: ${parsed.invalid.join(", ")}`);
      if (skipped.length) notice(skipped.join(" · "), "error");
    }
  }

  function initializeMetrics() {
    const training = new Set(),
      evaluation = new Set();
    for (const rows of Object.values(snapshot?.histories || {}))
      for (const row of rows)
        for (const [k, v] of Object.entries(row))
          if (
            finite(v) &&
            !k.startsWith("_") &&
            !["tokens", "global_step", "step", "train_tokens_seen"].includes(k)
          )
            training.add(`T:${k}`);
    for (const e of snapshot?.evaluations || [])
      for (const [k, v] of Object.entries(e.metrics || {}))
        if (finite(v)) evaluation.add(`E:${k}`);
    metricCatalog = [...training, ...evaluation].sort((a, b) =>
      a.localeCompare(b),
    );
    $("metric-options").innerHTML = metricCatalog
      .map((k) => `<option value="${esc(metricLabel(k))}"></option>`)
      .join("");
    const preferred = Data.defaultMetrics(metricCatalog);
    for (const key of ["metrics", "overviewMetrics"]) {
      const hadMetrics = state[key].length > 0;
      const valid = state[key].filter((metric) =>
        metricCatalog.includes(metric),
      );
      if (!state[key + "Customized"] || (hadMetrics && !valid.length)) {
        state[key] = [...preferred];
        state[key + "Customized"] = false;
      } else state[key] = valid;
    }
    for (const key of ["inferenceMetric", "scatterX", "scatterY"]) {
      if (!metricCatalog.includes(state[key])) state[key] = "";
    }
    const head = [
      ...preferred,
      ...metricCatalog.filter(
        (metric) => metric.startsWith("E:") && !metric.includes("_detailed/"),
      ),
    ];
    if (!state.inferenceMetric)
      state.inferenceMetric = head.find((k) => k.startsWith("E:")) || "";
    if (!state.scatterX)
      state.scatterX =
        preferred.find(
          (k) => k.startsWith("T:") && metricCatalog.includes(k),
        ) ||
        metricCatalog[0] ||
        "";
    if (!state.scatterY)
      state.scatterY =
        head.find((k) => k.startsWith("E:")) ||
        metricCatalog[1] ||
        metricCatalog[0] ||
        "";
  }

  function renderWorkspace() {
    if (!snapshot) return;
    const runs = activeRuns();
    conciseLabels = Data.conciseRunLabels(
      snapshot.runs,
      snapshot.comparison,
      state.selected,
    );
    $("run-name-mode").value = state.runNameMode;
    $("welcome").hidden = Boolean(runs.length);
    $("workspace").hidden = !runs.length;
    updateActionAvailability();
    if (!runs.length) return;
    if (!runs.some((r) => r.path === state.reference))
      state.reference = runs[0].path;
    $("comparison-title").textContent =
      runs.length === 1
        ? "One experiment, every angle."
        : `${runs.length} runs. One clear comparison.`;
    $("snapshot-meta").textContent =
      `${allEvals().length} evaluations · ${runs.reduce((count, run) => count + (snapshot.histories?.[run.path]?.length || 0), 0).toLocaleString()} recorded training points · Snapshot ${new Date(snapshot.fetched_at).toLocaleString()}`;
    renderLegend();
    $("reference").innerHTML = runs
      .map((r) => option(r.path, runName(r.path), state.reference))
      .join("");
    $("reference").title = runTitle(state.reference);
    const depths = Data.availableDepths(allEvals());
    const chosenDepths = Data.selectedDepths(allEvals(), state);
    const depthLabel = (value) => value === "unlogged" ? "Not logged" : `T = ${value}`;
    const depthOptions = [...depths, ...chosenDepths.filter((value) => !depths.includes(value))];
    const readouts = [
      ...new Set(
        allEvals().map((e) => String(e.settings?.readout ?? "unlogged")),
      ),
    ].sort();
    if (state.readout !== "all" && !readouts.includes(state.readout))
      state.readout = "all";
    $("depth-summary").textContent = state.depthMode === "longest"
      ? chosenDepths.length ? `Longest · ${depthLabel(chosenDepths[0])}` : "Longest · no logged depth"
      : state.depthMode === "all" ? "All depths"
        : chosenDepths.length ? chosenDepths.map(depthLabel).join(", ") : "No depths selected";
    $("depth-options").innerHTML = depthOptions.map((value) =>
      `<label class="depth-option"><input type="checkbox" value="${esc(value)}"${chosenDepths.includes(value) ? " checked" : ""}><span>${esc(depthLabel(value))}${depths.includes(value) ? "" : ' <small>· unavailable</small>'}</span></label>`,
    ).join("") || '<p class="depth-empty">No evaluation depths available.</p>';
    $("depth-longest").setAttribute("aria-pressed", String(state.depthMode === "longest"));
    $("depth-all").setAttribute("aria-pressed", String(state.depthMode === "all"));
    $("readout").innerHTML =
      option("all", "All readouts", state.readout) +
      readouts.map((v) => option(v, v, state.readout)).join("");
    const warnings = snapshot.warnings || [];
    $("warnings").hidden = !warnings.length;
    $("warnings-title").textContent =
      `${warnings.length} data ${warnings.length === 1 ? "note" : "notes"} to review`;
    $("warnings-list").innerHTML = warnings
      .map((w) => `<li>${esc(w)}</li>`)
      .join("");
    document.querySelectorAll(".tab").forEach((t) => {
      t.classList.toggle("active", t.dataset.tab === state.tab);
      t.setAttribute("aria-selected", String(t.dataset.tab === state.tab));
    });
    $("workspace-footer").textContent = offline
      ? "Frozen HTML snapshot · All embedded data and interactions are available offline. W&B links require a connection."
      : "Read-only W&B explorer · Values are preserved at source precision. Click a plotted point to inspect its provenance.";
    renderView();
    updateActionAvailability();
  }

  function renderLegend() {
    $("selected-legend").innerHTML = activeRuns().map((r) =>
      `<span class="legend-chip"><i class="color-dot" data-run-color="${esc(r.path)}" style="background:${color(r.path)}"></i><span title="${esc(runTitle(r.path))}">${esc(runName(r.path))}</span><a href="${wbLink(r.path)}" target="_blank" rel="noopener noreferrer" title="Open ${esc(r.id)} in W&B">↗</a><button data-remove-run="${esc(r.path)}" aria-label="Remove ${esc(r.name)}">×</button></span>`,
    ).join("");
  }

  function renderStyleControls() {
    $("run-style-controls").innerHTML = activeRuns().map((run) => {
      const style = runStyle(run.path, "auto");
      return `<fieldset class="run-style" data-run="${esc(run.path)}">
        <legend title="${esc(runTitle(run.path))}"><i class="color-dot" style="background:${style.color}"></i>${esc(runName(run.path))}</legend>
        <label>Color<input type="color" data-style="color" value="${Data.colorHex(style.color)}"></label>
        <label>Line style<select data-style="dash">${[
          ["auto", "Auto (default)"], ["solid", "Solid"], ["dash", "Dash"],
          ["dot", "Dot"], ["dashdot", "Dash-dot"], ["longdash", "Long dash"],
          ["longdashdot", "Long dash-dot"],
        ].map(([value, label]) => option(value, label, style.dash)).join("")}</select></label>
        <label>Alpha (opacity)<input type="number" data-style="alpha" min="0" max="1" step="0.1" value="${style.alpha}"></label>
        <label>Line width (px)<input type="number" data-style="lineWidth" min="0" max="12" step="0.5" value="${style.lineWidth}"></label>
        <label>Marker size (px)<input type="number" data-style="markerSize" min="0" max="32" step="any" value="${style.markerSize}"></label>
        <button class="button small" data-reset-style>Reset this run</button>
      </fieldset>`;
    }).join("");
  }

  document.querySelectorAll("[data-open-styles]").forEach((button) => {
    button.onclick = () => {
      renderStyleControls();
      $("style-dialog").showModal();
    };
  });
  $("run-style-controls").onchange = (event) => {
    const input = event.target;
    const key = input.dataset.style;
    if (!key || !input.reportValidity() || input.value === "") return;
    const row = input.closest("[data-run]");
    const path = row.dataset.run;
    const overrides = state.runStyles[path] ||= {};
    if (key === "dash" && input.value === "auto") delete overrides.dash;
    else overrides[key] = input.type === "number" ? input.valueAsNumber : input.value;
    row.querySelector(".color-dot").style.background = color(path);
    restylePlots();
  };
  $("run-style-controls").onclick = (event) => {
    const button = event.target.closest("[data-reset-style]");
    if (!button) return;
    const path = button.closest("[data-run]").dataset.run;
    delete state.runStyles[path];
    renderStyleControls();
    [...$("run-style-controls").children].find((row) => row.dataset.run === path)
      ?.querySelector("[data-reset-style]").focus();
    restylePlots();
  };
  $("reset-run-styles").onclick = () => {
    state.runStyles = {};
    renderStyleControls();
    restylePlots();
  };

  function styledTrace(trace) {
    const points = trace.customdata || [];
    if (!points.length) return trace;
    const styles = points.map((point) => runStyle(point.run, trace.meta?.defaultDash));
    const first = styles[0];
    const lines = trace.mode.includes("lines");
    return {
      ...trace,
      opacity: lines ? first.alpha : 1,
      ...(lines ? { line: { ...trace.line, color: first.color, width: first.lineWidth, dash: first.dash } } : {}),
      marker: {
        ...trace.marker,
        color: lines ? first.color : styles.map((style, i) =>
          state.runStyles[points[i].run]?.color ? style.color : trace.meta?.groupColor || style.color,
        ),
        size: lines ? first.markerSize : styles.map((style) => style.markerSize),
        opacity: lines ? 1 : styles.map((style) => style.alpha),
      },
    };
  }

  function restylePlots() {
    renderLegend();
    document.querySelectorAll("[data-run-color]").forEach((dot) => {
      dot.style.background = color(dot.dataset.runColor);
    });
    // Restyle the live traces so zoom, legend visibility and fullscreen survive.
    document.querySelectorAll(".js-plotly-plot").forEach((element) => {
      const styled = element.data.map(styledTrace);
      const update = {
        "marker.color": styled.map((trace) => trace.marker.color),
        "marker.size": styled.map((trace) => trace.marker.size),
        "marker.opacity": styled.map((trace) => trace.marker.opacity),
        opacity: styled.map((trace) => trace.opacity),
      };
      if (styled.some((trace) => trace.mode.includes("lines"))) Object.assign(update, {
        "line.color": styled.map((trace) => trace.line?.color),
        "line.width": styled.map((trace) => trace.line?.width),
        "line.dash": styled.map((trace) => trace.line?.dash),
      });
      Plotly.restyle(element, update);
    });
  }

  function checkpoints(path) {
    const result = new Map();
    for (const e of allEvals().filter((e) => e.source_run === path)) {
      const c = e.checkpoint || {};
      const key = c.sha256
        ? `sha:${c.sha256}`
        : finite(c.step)
          ? `step:${c.step}`
          : `eval:${e.path}`;
      result.set(key, {
        key,
        ...c,
      });
    }
    if (!result.size)
      for (const row of snapshot.histories?.[path] || [])
        if (finite(row._step))
          result.set(String(row._step), {
            key: String(row._step),
            step: row._step,
            tokens: row.tokens,
          });
    return [...result.values()].sort((a, b) => (b.step ?? -1) - (a.step ?? -1));
  }

  function selectedCheckpoint(path) {
    const cs = checkpoints(path),
      chosen = state.checkpoints[path];
    return cs.find((c) => c.key === chosen) || cs[0] || null;
  }

  function atCheckpoint(e) {
    const c = selectedCheckpoint(e.source_run);
    return (
      c &&
      (c.sha256
        ? e.checkpoint?.sha256 === c.sha256
        : !e.checkpoint?.sha256 &&
          (finite(c.step)
            ? e.checkpoint?.step === c.step
            : c.key === `eval:${e.path}`))
    );
  }

  function checkpointPickers() {
    return `<div class="checkpoint-picker">${activeRuns()
      .map(
        (r) =>
          `<label class="field checkpoint-control"><span title="${esc(runTitle(r.path))}"><i class="color-dot" data-run-color="${esc(r.path)}" style="background:${color(r.path)}"></i>${esc(runName(r.path))}</span><select data-checkpoint="${esc(r.path)}">${checkpoints(
            r.path,
          )
            .map((c) =>
              option(
                c.key,
                finite(c.step)
                  ? `Step ${compact(c.step)}${finite(c.tokens) ? ` · ${compact(c.tokens)} tokens` : ""}${c.sha256 ? ` · ${c.sha256.slice(0, 7)}` : ""}`
                  : `Checkpoint ${c.sha256 ? c.sha256.slice(0, 7) : "step unknown"}`,
                selectedCheckpoint(r.path)?.key,
              ),
            )
            .join("")}</select></label>`,
      )
      .join("")}</div>`;
  }
  const trainValues = (path, key, step) =>
    Data.trainValues(snapshot.histories, path, key, step);
  const lookup = (evaluation, metric) =>
    Data.lookup(snapshot.histories, evaluation, metric);

  function referenceValue(e, id) {
    if (e.source_run === state.reference) return null;
    if (id.startsWith("T:")) {
      const c = selectedCheckpoint(state.reference);
      const values = c
        ? trainValues(state.reference, metricKey(id), c.step)
        : [];
      const selected = lookup(e, id);
      if (
        metricKey(id).startsWith("eval/") &&
        (selected.length !== 1 ||
          values.length !== 1 ||
          values[0].row["eval/t_eval"] !== selected[0].row["eval/t_eval"])
      )
        return null;
      return values.length === 1 ? values[0].value : null;
    }
    const candidates = selectedEvals().filter(
      (r) =>
        r.source_run === state.reference &&
        atCheckpoint(r) &&
        parameterSignature(r) === parameterSignature(e) &&
        proto(r, id) !== "unrecorded" &&
        proto(r, id) === proto(e, id) &&
        finite(r.metrics?.[metricKey(id)]),
    );
    return candidates.length === 1
      ? candidates[0].metrics[metricKey(id)]
      : null;
  }

  function valueCell(e, id) {
    const values = lookup(e, id),
      reference = referenceValue(e, id);
    if (!values.length)
      return '<td class="number missing" title="No measurement exists at this checkpoint under these settings">—</td>';
    const content = values
      .map((value) => {
        const horizon = value.row?.["eval/t_eval"];
        const context =
          id.startsWith("T:eval/") && finite(horizon)
            ? `<small class="metric-context">validation T=${horizon}</small>`
            : "";
        const delta = finite(reference)
          ? `<span class="delta" title="Raw difference versus the reference: ${esc(exact(value.value - reference))}">${value.value - reference > 0 ? "+" : ""}${fmt(value.value - reference)}</span>`
          : "";
        return `<strong title="Exact value: ${esc(exact(value.value))}">${fmt(value.value)}</strong>${context}${delta}`;
      })
      .join("<br>");
    return `<td class="number">${content}</td>`;
  }

  function metricChips(metrics, type) {
    return `<div class="metric-tags">${metrics.map((m) => `<span class="metric-tag" title="${esc(metricLabel(m))}">${esc(metricShort(m))}<button data-remove-metric="${esc(m)}" data-metric-target="${type}" aria-label="Remove ${esc(metricLabel(m))}">×</button></span>`).join("")}</div>`;
  }

  function renderOverview() {
    const runs = activeRuns(),
      evals = selectedEvals().filter(atCheckpoint),
      ncp = new Set(
        allEvals().map(
          (e) =>
            `${e.source_run}:${e.checkpoint?.step}:${e.checkpoint?.sha256}`,
        ),
      ).size,
      families = new Set(
        allEvals().flatMap((e) => Object.keys(e.statuses || e.protocols || {})),
      ).size;
    const metrics = state.overviewMetrics;
    let rows = evals
      .map(
        (e) =>
          `<tr><td class="run-cell"><strong title="${esc(runTitle(e.source_run))}"><i class="color-dot" data-run-color="${esc(e.source_run)}" style="background:${color(e.source_run)}"></i>${esc(runName(e.source_run))}</strong><small>Step ${compact(e.checkpoint?.step)} · <a href="${wbLink(e.path)}" target="_blank" rel="noopener noreferrer">${esc(e.id)} ↗</a></small></td><td class="variant-cell"><strong>${esc(evalVariant(e))}</strong><small>${Object.entries(
            e.protocols || {},
          )
            .map(([k, v]) => `${esc(k)} ${esc(String(v).slice(0, 7))}`)
            .join(
              " · ",
            )}</small></td>${metrics.map((m) => valueCell(e, m)).join("")}<td><div class="status-list">${statusPills(e)}</div></td></tr>`,
      )
      .join("");
    for (const r of runs.filter(
      (r) => !evals.some((e) => e.source_run === r.path),
    )) {
      const c = selectedCheckpoint(r.path),
        e = {
          source_run: r.path,
          checkpoint: c,
          metrics: {},
        };
      rows += `<tr><td class="run-cell"><strong title="${esc(runTitle(r.path))}"><i class="color-dot" data-run-color="${esc(r.path)}" style="background:${color(r.path)}"></i>${esc(runName(r.path))}</strong><small>${c ? `Step ${compact(c.step)}` : "No checkpoints available"}</small></td><td class="variant-cell">No matching evaluation</td>${metrics.map((m) => valueCell(e, m)).join("")}<td class="missing">Not evaluated / not loaded</td></tr>`;
    }
    $("view-content").innerHTML =
      `<div class="mini-stats"><div class="mini-stat"><strong>${runs.length}</strong><span>Training runs</span></div><div class="mini-stat"><strong>${ncp}</strong><span>Evaluated checkpoints</span></div><div class="mini-stat"><strong>${allEvals().length}</strong><span>Evaluation variants</span></div><div class="mini-stat"><strong>${families}</strong><span>Benchmark families</span></div></div><section class="panel"><div class="panel-heading"><div><h3>Performance at a glance</h3><p>Choose a checkpoint for each run. Every evaluation variant keeps its own row.</p></div></div>${checkpointPickers()}<div class="controls-row">${metricInput("Add a metric", "overview-add", "")}<button class="button small" id="overview-add-button">Add metric</button><button class="text-button" id="overview-preset">Reset to key metrics</button></div>${metricChips(metrics, "overviewMetrics")}<div class="table-scroll"><table class="data-table"><thead><tr><th>Run / checkpoint</th><th>Evaluation settings / protocol</th>${metrics.map((m) => `<th class="number" title="${esc(metricLabel(m))}">${esc(metricShort(m))}<br><span class="score-direction">${m.startsWith("T:") ? "training" : "benchmark"}</span></th>`).join("")}<th>Evaluation status</th></tr></thead><tbody>${rows}</tbody></table></div><div class="protocol-note">Δ = selected value − reference value. Benchmark deltas require identical logged protocols and inference settings with one unambiguous reference. Training values use the exact checkpoint step and matching validation horizons for deltas; — means unavailable. Deltas do not imply a better or worse outcome.</div></section>`;
    bindMetricAdder("overview-add", "overview-add-button", "overviewMetrics");
    $("overview-preset").onclick = () => {
      state.overviewMetricsCustomized = false;
      initializeMetrics();
      renderView();
    };
  }

  function bindMetricAdder(input, button, target) {
    const add = () => {
      const id = metricFromInput($(input).value);
      if (!id) {
        notice("Choose a metric from the suggestions.", "error");
        return;
      }
      if (!state[target].includes(id)) state[target].push(id);
      state[target + "Customized"] = true;
      renderView();
    };
    $(button).onclick = add;
    $(input).onkeydown = (e) => {
      if (e.key === "Enter") add();
    };
  }

  function chartLayout(title, xTitle, yTitle, uid) {
    const saved = zoom[uid] || {};
    const ranges = {};
    for (const axis of ["xaxis", "yaxis"])
      if (saved[`${axis}.range[0]`] !== undefined)
        ranges[axis] = [saved[`${axis}.range[0]`], saved[`${axis}.range[1]`]];
    return {
      font: {
        family: "-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif",
        color: "#536c7d",
        size: 16,
      },
      paper_bgcolor: "#fff",
      plot_bgcolor: "#fff",
      margin: {
        l: 85,
        r: 25,
        t: 22,
        b: 115,
      },
      xaxis: {
        title: {
          text: xTitle,
          standoff: 18,
          font: { size: 18 },
        },
        tickfont: { size: 15 },
        gridcolor: "#edf1f4",
        zeroline: false,
        ticks: "outside",
        tickcolor: "#d9e1e6",
        ...(ranges.xaxis
          ? {
              range: ranges.xaxis,
              autorange: false,
            }
          : {}),
      },
      yaxis: {
        title: {
          text: yTitle,
          standoff: 16,
          font: { size: 18 },
        },
        tickfont: { size: 15 },
        gridcolor: "#edf1f4",
        zeroline: false,
        ticks: "outside",
        tickcolor: "#d9e1e6",
        ...(ranges.yaxis
          ? {
              range: ranges.yaxis,
              autorange: false,
            }
          : {}),
      },
      legend: {
        orientation: "h",
        y: -0.24,
        x: 0,
        font: {
          size: 16,
        },
      },
      hovermode: "closest",
      hoverlabel: {
        bgcolor: "#fff",
        align: "left",
        font: {
          color: "#162b3a",
          size: 15,
        },
        bordercolor: "#bdc9d2",
      },
      uirevision: uid,
      dragmode: "zoom",
    };
  }

  let fullscreenPlot = null;

  function resizePlot(element) {
    requestAnimationFrame(() => {
      if (element.isConnected && element.data && element.clientWidth)
        Plotly.Plots.resize(element);
    });
  }

  function restoreFullscreenPlot() {
    if (!fullscreenPlot) return;
    const { element, placeholder, button } = fullscreenPlot;
    fullscreenPlot = null;
    placeholder.replaceWith(element);
    resizePlot(element);
    if (button.isConnected) button.focus();
  }

  function openFullscreenPlot(element, button) {
    if (fullscreenPlot) return;
    const placeholder = document.createComment("fullscreen plot position");
    element.before(placeholder);
    fullscreenPlot = { element, placeholder, button };
    $("plot-title").textContent =
      element.closest(".panel")?.querySelector("h3")?.textContent || "Fullscreen plot";
    // Move the live plot: zoom, hidden traces, hover and click listeners survive.
    $("fullscreen-plot-host").append(element);
    $("plot-dialog").showModal();
    resizePlot(element);
  }

  $("plot-dialog").addEventListener("close", restoreFullscreenPlot);

  function drawPlot(id, traces, layout, pointHandler, version) {
    const el = $(id);
    if (!el) return;
    if (!window.Plotly) {
      el.innerHTML = empty(
        "Plotly is unavailable",
        "Install the explorer dependencies and reload the page.",
      );
      return;
    }
    if (!traces.length) {
      el.innerHTML = empty(
        "No matching measurements",
        "Try a different metric, checkpoint, or evaluation filter. Missing values are never replaced by zero.",
      );
      el.style.height = "240px";
      el.style.minHeight = "240px";
      return;
    }
    // Intercept before Plotly's drag-layer wheel handler, leaving native page
    // scrolling untouched. Only Command+wheel reaches Plotly's zoom handler.
    el.addEventListener("wheel", (event) => {
      if (!event.metaKey) event.stopImmediatePropagation();
    }, { capture: true, passive: true });
    Plotly.newPlot(el, traces.map(styledTrace), layout, plotConfig).then(() => {
      if (version !== renderVersion) return;
      const toolbar = document.createElement("div");
      toolbar.className = "plot-toolbar";
      const expand = document.createElement("button");
      expand.className = "button small";
      expand.textContent = "⛶ Fullscreen";
      expand.setAttribute("aria-label", `Fullscreen ${el.closest(".panel")?.querySelector("h3")?.textContent || "plot"}`);
      expand.onclick = () => openFullscreenPlot(el, expand);
      toolbar.append(expand);
      el.before(toolbar);
      el.on("plotly_click", (event) => {
        const p = event.points[0];
        if (pointHandler) pointHandler(p);
        else if (p.customdata) showPoint(p.customdata);
      });
      el.on("plotly_relayout", (event) => {
        if (event["xaxis.autorange"] || event["yaxis.autorange"])
          delete zoom[layout.uirevision];
        else {
          const z = zoom[layout.uirevision] || {};
          for (const [k, v] of Object.entries(event))
            if (/^[xy]axis[0-9]*\.range\[[01]\]$/.test(k)) z[k] = v;
          zoom[layout.uirevision] = z;
        }
      });
    });
  }
  const trainTraceGroups = (path, id, axis) =>
    Data.trainingGroups(snapshot.histories, path, id, axis);
  const evaluationGroups = (evaluations, id, axis, inference) =>
    Data.evaluationGroups(evaluations, id, axis, inference);

  const hoverRun = (path) => `<b>${esc(short(runName(path), 48))}</b>`;
  const hoverDepth = (point) => {
    const depth = point.e ? evalDepth(point.e) : point.horizon;
    return depth == null ? "" : ` · T=${esc(depth)}`;
  };

  function trace(points, name, path, dash = "solid", symbol = "circle", xLabel = state.axis === "tokens" ? "Tokens" : "Step") {
    return {
      type: "scatter",
      mode: "lines+markers",
      name,
      meta: { defaultDash: dash },
      line: {
        color: color(path),
        width: 3,
        dash,
      },
      marker: {
        color: color(path),
        size: 12,
        symbol,
        line: {
          color: "#fff",
          width: 1,
        },
      },
      x: points.map((p) => p.x),
      y: points.map((p) => p.y),
      customdata: points,
      connectgaps: false,
      hovertext: points.map(
        (p) =>
          `${hoverRun(p.run)}<br>${esc(metricShort(p.metric))}: <b>${esc(exact(p.y))}</b><br>${esc(xLabel)}: ${typeof p.x === "number" ? esc(exact(p.x)) : esc(p.x)}${xLabel === "Inference depth T" ? "" : hoverDepth(p)}`,
      ),
      hovertemplate: "%{hovertext}<extra></extra>",
    };
  }

  function renderTrajectories(version) {
    $("view-content").innerHTML =
      `<section class="panel"><div class="panel-heading"><div><h3>Learning trajectories</h3><p>Training history and benchmark scores across checkpoints. Each metric gets its own scale.</p></div></div><div class="controls-row">${metricInput("Add a metric", "trajectory-add", "")}<button class="button small" id="trajectory-add-button">Add plot</button><button class="text-button" id="trajectory-preset">Reset to six key metrics</button>${fieldSelect(
        "Training progress",
        "trajectory-axis",
        [
          ["tokens", "Training tokens"],
          ["step", "Training updates"],
        ],
        state.axis,
      )}</div>${metricChips(state.metrics, "metrics")}<div class="subtle-note">Hold ⌘ while scrolling to zoom, or drag a region. Each plot zooms independently; normal scrolling moves the page. Different protocols and validation horizons are separate traces.</div></section><div class="trajectory-grid">${state.metrics.map((m, i) => `<section class="panel"><div class="panel-heading"><div><h3>${esc(metricShort(m))}</h3><p>${esc(metricLabel(m))}</p></div></div><div id="trajectory-${i}" class="chart"></div><div class="chart-note"><span>Click any point for the exact value and its source.</span><span>${m.startsWith("T:") ? "Every logged observation" : "Checkpoint evaluations · variants shown separately"}</span></div></section>`).join("") || `<section class="panel">${empty("Add your first metric", "Choose a training or benchmark metric above.")}</section>`}</div>`;
    bindMetricAdder("trajectory-add", "trajectory-add-button", "metrics");
    $("trajectory-preset").onclick = () => {
      state.metricsCustomized = false;
      initializeMetrics();
      renderView();
    };
    $("trajectory-axis").onchange = (e) => {
      state.axis = e.target.value;
      renderView();
    };
    state.metrics.forEach((m, i) => {
      const traces = [];
      if (m.startsWith("T:"))
        for (const r of activeRuns())
          trainTraceGroups(r.path, m, state.axis).forEach((g, ix) =>
            traces.push(
              trace(
                g.points,
                `${runName(r.path)}${g.suffix}`,
                r.path,
                ix % 2 ? "dot" : "solid",
                ix ? "circle-open" : "circle",
              ),
            ),
          );
      else
        evaluationGroups(selectedEvals(), m, state.axis).forEach((g, ix) =>
          traces.push(
            trace(
              g.points,
              `${runName(g.e.source_run)} · ${evalVariant(g.e)} · ${proto(g.e, m).slice(0, 6)}`,
              g.e.source_run,
              ["solid", "dash", "dot", "dashdot"][ix % 4],
            ),
          ),
        );
      drawPlot(
        `trajectory-${i}`,
        traces,
        chartLayout(
          m,
          state.axis === "tokens" ? "Training tokens" : "Training updates",
          metricShort(m),
          `trajectory:${m}:${state.axis}`,
        ),
        null,
        version,
      );
    });
  }

  function renderInference(version) {
    const metric = state.inferenceMetric;
    $("view-content").innerHTML =
      `<section class="panel"><div class="panel-heading"><div><h3>Inference at a fixed checkpoint</h3><p>Compare inference depth or step size while holding each model checkpoint fixed.</p></div></div>${checkpointPickers()}<div class="controls-row">${metricInput("Benchmark metric", "inference-metric", metric)}${fieldSelect(
        "Sweep axis",
        "sweep-axis",
        [
          ["inference_steps", "Inference depth T"],
          ["inference_h", "Inference step size h"],
          ["kl_beta", "KL β"],
          ["inference_prior_mix", "Prior mix"],
          ["inference_prior_retention", "Prior retention"],
        ],
        state.sweepAxis,
      )}</div><div id="inference-chart" class="chart tall"></div><div class="protocol-note">Each curve holds other logged inference settings fixed. Check the evaluation comparison for benchmark settings and implementation differences. Multiple observations at the same x-coordinate remain separate.</div></section>`;
    $("inference-metric").onchange = (e) => {
      const m = metricFromInput(e.target.value);
      if (m?.startsWith("E:")) {
        state.inferenceMetric = m;
        renderView();
      } else notice("Inference sweeps require a benchmark metric.", "error");
    };
    $("sweep-axis").onchange = (e) => {
      state.sweepAxis = e.target.value;
      renderView();
    };
    const axisLabel = $("sweep-axis").selectedOptions[0].textContent,
      evals = selectedEvals().filter(atCheckpoint),
      traces = metric?.startsWith("E:")
        ? evaluationGroups(evals, metric, state.sweepAxis, true).map((g, i) =>
            trace(
              g.points,
              `${runName(g.e.source_run)} · ${g.e.settings?.readout || "?"}${state.sweepAxis !== "inference_steps" ? ` · T=${evalDepth(g.e) ?? "?"}` : ""}`,
              g.e.source_run,
              ["solid", "dash", "dot", "dashdot"][i % 4],
              "circle",
              axisLabel,
            ),
          )
        : [];
    const xaxis = Data.inferenceAxis(traces.flatMap((series) => series.x));
    const layout = chartLayout(
      metric,
      axisLabel,
      metricShort(metric),
      `inference:${metric}:${state.sweepAxis}:${canonical(xaxis)}`,
    );
    // Category positions are distinct from numeric coordinates. The axis identity
    // keeps saved linear zoom ranges away from categorical "Infinity" sweeps.
    layout.xaxis = { ...layout.xaxis, ...xaxis };
    drawPlot("inference-chart", traces, layout, null, version);
  }
  const scatterPoints = (x, y) =>
    Data.scatterPoints(
      snapshot.histories,
      selectedEvals(),
      state.selected,
      x,
      y,
    );

  function renderScatter(version) {
    const configKeys = [
      ...new Set(
        activeRuns().flatMap((r) =>
          Object.entries(flatten(r.config))
            .filter(
              ([, v]) =>
                v === null ||
                ["string", "number", "boolean"].includes(typeof v),
            )
            .map(([k]) => k),
        ),
      ),
    ].sort();
    $("view-content").innerHTML =
      `<section class="panel"><div class="panel-heading"><div><h3>Explore metric relationships</h3><p>Connect training behavior with downstream performance. Each dot retains its checkpoint and evaluation provenance.</p></div></div><div class="controls-row">${metricInput("Horizontal metric", "scatter-x", state.scatterX)}${metricInput("Vertical metric", "scatter-y", state.scatterY)}${fieldSelect("Color by", "scatter-color", [["run", "Training run"], ...configKeys.map((k) => [k, short(k, 45)])], state.scatterColor)}</div><div id="scatter-chart" class="chart tall"></div><div class="chart-note"><span>Mixed training / benchmark pairs use training measurements at the exact checkpoint update.</span><span>Ambiguous or missing pairs are omitted.</span></div></section>`;
    for (const axis of ["x", "y"])
      $(`scatter-${axis}`).onchange = (e) => {
        const m = metricFromInput(e.target.value);
        if (m) {
          state[axis === "x" ? "scatterX" : "scatterY"] = m;
          renderView();
        }
      };
    $("scatter-color").onchange = (e) => {
      state.scatterColor = e.target.value;
      renderView();
    };
    const points = scatterPoints(state.scatterX, state.scatterY),
      groups = new Map();
    for (const p of points) {
      const value =
        state.scatterColor === "run"
          ? p.run
          : (JSON.stringify(
              flatten(runFor(p.run).config)[state.scatterColor],
            ) ?? "Not logged");
      if (!groups.has(value)) groups.set(value, []);
      groups.get(value).push(p);
    }
    const traces = [...groups].map(([group, pts], i) => ({
      type: "scatter",
      mode: "markers",
      name: state.scatterColor === "run" ? runName(group) : group,
      meta: { groupColor: state.scatterColor === "run" ? null : colors[i % colors.length] },
      x: pts.map((p) => p.x),
      y: pts.map((p) => p.y),
      customdata: pts,
      hovertext: pts.map(
        (p) =>
          `${hoverRun(p.run)}<br>${esc(metricShort(state.scatterY))}: <b>${esc(exact(p.y))}</b><br>${esc(metricShort(state.scatterX))}: ${esc(exact(p.x))}${hoverDepth(p)}`,
      ),
      marker: {
        color:
          state.scatterColor === "run"
            ? color(group)
            : colors[i % colors.length],
        size: 12,
        symbol: "circle",
        opacity: 1,
        line: {
          color: "#fff",
          width: 1,
        },
      },
      hovertemplate: "%{hovertext}<extra></extra>",
    }));
    drawPlot(
      "scatter-chart",
      traces,
      chartLayout(
        "",
        metricShort(state.scatterX),
        metricShort(state.scatterY),
        `scatter:${state.scatterX}:${state.scatterY}`,
      ),
      null,
      version,
    );
  }
  const datasetRows = (evaluation, family) =>
    Data.datasetRows(evaluation, family, snapshot.details);

  function renderDatasets(version) {
    const evals = selectedEvals().filter(atCheckpoint);
    const families = [
      ...new Set(
        selectedEvals().flatMap((e) => Object.keys(e.protocols || {})),
      ),
    ].sort();
    if (!families.includes(state.datasetFamily))
      state.datasetFamily = families[0] || "sae_probes";
    const family = state.datasetFamily;
    const records = evals.map((e) => ({ e, rows: datasetRows(e, family) }));
    const metrics = [
      ...new Set(records.flatMap((r) => r.rows.map((row) => row.metric))),
    ].sort();
    if (!metrics.includes(state.datasetMetric)) {
      state.datasetMetric =
        metrics.find((m) => /sae_top1.*(acc|accuracy)/.test(m)) ||
        metrics.find((m) => /sae_top5/.test(m)) ||
        metrics[0] ||
        "";
    }
    const metric = state.datasetMetric;
    const items = [
      ...new Set(
        records.flatMap((r) =>
          r.rows.filter((row) => row.metric === metric).map((row) => row.item),
        ),
      ),
    ].sort();
    const displayRecords = records.filter(
      (r) => r.e.protocols?.[family] || r.rows.length,
    );
    const navailable = records.filter((r) =>
      r.rows.some((row) => row.metric === metric),
    ).length;
    const missingNative = evals.filter(
      (e) =>
        e.protocols?.[family] && !snapshot.details?.[`${e.path}::${family}`],
    );
    const headers = displayRecords
      .map(
        ({ e }) =>
          `<th class="number" title="${esc(runTitle(e.source_run))}">${esc(runName(e.source_run))}<br>${esc(evalVariant(e))}<br><span class="mono">${esc(e.id)}</span></th>`,
      )
      .join("");
    const cells = (item, record) => {
      const { e, rows } = record;
      const values = rows.filter((r) => r.item === item && r.metric === metric);
      const refs = records
        .filter(
          (r) =>
            r.e.source_run === state.reference &&
            parameterSignature(r.e) === parameterSignature(e) &&
            proto(r.e, family + "/x") !== "unrecorded" &&
            proto(r.e, family + "/x") === proto(e, family + "/x"),
        )
        .flatMap((r) =>
          r.rows.filter((v) => v.item === item && v.metric === metric),
        );
      const content = values
        .map((v) => {
          const delta =
            refs.length === 1 && e.source_run !== state.reference
              ? `<span class="delta">${v.value - refs[0].value > 0 ? "+" : ""}${fmt(v.value - refs[0].value)}</span>`
              : "";
          return `<span title="Exact: ${esc(exact(v.value))}">${fmt(v.value)}</span>${delta}`;
        })
        .join("<br>");
      return `<td class="number">${content || '<span class="missing">—</span>'}</td>`;
    };
    const body = items
      .map(
        (item) =>
          `<tr><td title="${esc(item)}">${esc(short(item, 85))}</td>${displayRecords.map((record) => cells(item, record)).join("")}</tr>`,
      )
      .join("");
    const familyControl = fieldSelect(
      "Benchmark family",
      "dataset-family",
      families.map((f) => [f, f]),
      family,
    );
    const metricControl = fieldSelect(
      "Per-item metric",
      "dataset-metric",
      metrics.length
        ? metrics.map((m) => [m, m])
        : [["", "No detail metrics loaded"]],
      metric,
    );
    const detailNote = offline
      ? "Native detail downloads are unavailable in this snapshot."
      : "Native detail downloads are included in subsequent HTML exports.";
    $("view-content").innerHTML = `<section class="panel">
      <div class="panel-heading"><div><h3>Where the performance comes from</h3><p>Inspect individual datasets, tasks, entities, or attributes. Missing results retain their gaps.</p></div></div>
      ${checkpointPickers()}
      <div class="controls-row dataset-controls">${familyControl}${metricControl}<button id="fetch-details" class="button small" ${!missingNative.length || offline ? "disabled" : ""}>Load native details</button></div>
      <div class="subtle-note">${items.length} distinct items · selected metric available in ${navailable} of ${displayRecords.length} evaluation variants. ${detailNote}</div>
      <div id="dataset-chart" class="chart tall"></div>
      <div class="table-scroll"><table class="data-table"><thead><tr><th>Dataset / task / item</th>${headers}</tr></thead><tbody>${body}</tbody></table></div>
      <div class="protocol-note">Raw differences are shown only for matching evaluation protocols and settings. Task coverage can differ; compare the same items when interpreting aggregate scores.</div>
    </section>`;
    $("dataset-family").onchange = (e) => {
      state.datasetFamily = e.target.value;
      state.datasetMetric = "";
      renderView();
    };
    $("dataset-metric").onchange = (e) => {
      state.datasetMetric = e.target.value;
      renderView();
    };
    $("fetch-details").onclick = async () => {
      if (busy) return;
      setBusy(true, `Loading ${family} detail artifacts…`);
      const failures = [];
      try {
        snapshot.details ||= {};
        for (let i = 0; i < missingNative.length; i++) {
          const e = missingNative[i];
          $("busy-message").textContent =
            `Loading ${family} details ${i + 1}/${missingNative.length}…`;
          try {
            snapshot.details[`${e.path}::${family}`] = await (
              await api("/api/details", {
                evaluation: e.path,
                family,
                refresh: true,
              })
            ).json();
          } catch (error) {
            failures.push(`${e.id}: ${error.message}`);
          }
        }
        renderView();
        if (failures.length) notice(failures.join(" · "), "error");
      } finally {
        setBusy(false);
      }
    };
    const traces = displayRecords
      .filter((record) => record.rows.some((row) => row.metric === metric))
      .map(({ e, rows }, i) => {
        const values = items.map((item) =>
          rows.filter((row) => row.item === item && row.metric === metric),
        );
        return {
          type: "scatter",
          mode: "markers",
          name: `${runName(e.source_run)} · ${evalVariant(e)} · ${e.id}`,
          x: values.map((v) => (v.length === 1 ? v[0].value : null)),
          y: items,
          customdata: values.map((v, j) => ({
            kind: "evaluation",
            e,
            run: e.source_run,
            metric: `E:${family}_detailed/${items[j]}/${metric}`,
            x: v.length === 1 ? v[0].value : null,
            y: v.length === 1 ? v[0].value : null,
            item: items[j],
          })),
          hovertext: values.map(
            (v, j) =>
              `${hoverRun(e.source_run)}<br>${esc(short(items[j], 55))}<br><b>${v.length === 1 ? esc(exact(v[0].value)) : "Multiple measurements"}</b>${hoverDepth({ e })}`,
          ),
          marker: {
            color: color(e.source_run),
            symbol: "circle",
            size: 12,
            opacity: 1,
          },
          hovertemplate: "%{hovertext}<extra></extra>",
        };
      });
    const layout = chartLayout("", metric, "", `datasets:${family}:${metric}`);
    layout.margin.l = 170;
    layout.margin.b = 100;
    layout.yaxis = {
      ...layout.yaxis,
      type: "category",
      tickfont: { size: 14 },
    };
    layout.legend.y = -0.2;
    if (!layout.yaxis.range) {
      if (items.length > 24) {
        layout.yaxis.range = [23.5, -0.5];
        layout.yaxis.autorange = false;
      } else layout.yaxis.autorange = "reversed";
    }
    drawPlot("dataset-chart", traces, layout, null, version);
  }

  function renderView() {
    if ($("plot-dialog").open) $("plot-dialog").close();
    restoreFullscreenPlot();
    renderVersion++;
    if (window.Plotly)
      document
        .querySelectorAll(".js-plotly-plot")
        .forEach((el) => Plotly.purge(el));
    const renderers = {
      overview: renderOverview,
      trajectories: renderTrajectories,
      inference: renderInference,
      scatter: renderScatter,
      datasets: renderDatasets,
    };
    (renderers[state.tab] || renderOverview)(renderVersion);
    document.querySelectorAll("[data-checkpoint]").forEach(
      (el) =>
        (el.onchange = (e) => {
          state.checkpoints[e.target.dataset.checkpoint] = e.target.value;
          renderView();
        }),
    );
    document.querySelectorAll("[data-remove-metric]").forEach(
      (el) =>
        (el.onclick = () => {
          state[el.dataset.metricTarget] = state[
            el.dataset.metricTarget
          ].filter((m) => m !== el.dataset.removeMetric);
          state[el.dataset.metricTarget + "Customized"] = true;
          renderView();
        }),
    );
    updateActionAvailability();
  }

  function comparisonSubset() {
    const training = compareSource === "training";
    const source = training
      ? snapshot.comparison
      : snapshot.evaluation_comparison;
    const chosen = training
      ? activeRuns().map((r) => r.path)
      : selectedEvals()
          .filter(atCheckpoint)
          .map((e) => e.path);
    return Data.comparisonSubset(source, chosen);
  }

  function renderComparison() {
    if (!snapshot) return;
    const data = comparisonSubset(),
      search = $("param-search").value.trim().toLowerCase(),
      paths = data.run_paths;
    $("diff-count").textContent = data.difference_count;
    $("shared-count").textContent = data.shared_count;
    $("compare-title").textContent =
      compareMode === "differences" ? "What changed?" : "What stayed the same?";
    $("compare-description").textContent =
      compareSource === "training"
        ? "Model and training settings, with operational noise removed."
        : "Effective inference and benchmark settings at the selected checkpoints.";
    $("differences-tab").classList.toggle(
      "active",
      compareMode === "differences",
    );
    $("shared-tab").classList.toggle("active", compareMode === "shared");
    document
      .querySelectorAll("[data-compare-source]")
      .forEach((el) =>
        el.classList.toggle(
          "active",
          el.dataset.compareSource === compareSource,
        ),
      );
    const headers = paths
      .map((path) => {
        const e = (snapshot.evaluations || []).find((e) => e.path === path);
        const run = e ? runFor(e.source_run) : runFor(path);
        return `<th title="${esc(runTitle(run.path))}"><span class="color-dot" data-run-color="${esc(run.path)}" style="background:${color(run.path)}"></span> ${esc(runName(run.path))}<br><span class="muted mono">${esc(e?.id || run.id)}</span>${e ? `<br><span class="muted">${esc(evalVariant(e))}</span>` : ""}</th>`;
      })
      .join("");
    let count = 0;
    const sections = data.groups
      .map((group) => {
        const rows = group[compareMode].filter((row) =>
          `${row.key} ${row.label}`.toLowerCase().includes(search),
        );
        count += rows.length;
        if (!rows.length) return "";
        return `<tr class="group-heading"><td colspan="${paths.length + 1}">${esc(group.name)}</td></tr>${rows.map((row) => `<tr><td>${esc(row.label)}<span class="param-key">${esc(row.key)}</span></td>${row.values.map((v) => `<td><span class="param-value ${!v.present ? "missing" : v.value === null ? "null" : compareMode === "differences" ? "diff-value" : ""}">${!v.present ? "Not logged" : v.value === null ? "null (explicit)" : esc(typeof v.value === "string" ? v.value : JSON.stringify(v.value, null, Array.isArray(v.value) || typeof v.value === "object" ? 2 : 0))}</span></td>`).join("")}</tr>`).join("")}`;
      })
      .join("");
    $("param-table").innerHTML = count
      ? `<table class="data-table"><thead><tr><th>Hyperparameter</th>${headers}</tr></thead><tbody>${sections}</tbody></table>`
      : empty(
          paths.length < 2 && compareMode === "differences"
            ? "Select at least two runs to see differences"
            : search
              ? "No matching hyperparameters"
              : compareMode === "differences"
                ? "These functional settings match."
                : "No shared settings found.",
          compareMode === "differences"
            ? "Open Shared settings to inspect the important parameters in common."
            : "Try another selection or clear the search.",
        );
    $("ignored-info").textContent =
      `${data.ignored_count} operational / identity fields omitted · ${paths.length} ${compareSource === "training" ? "training runs" : "evaluation variants"} · Missing ≠ explicit null`;
    const raw = paths.map((path) => {
      const r = [
        ...(snapshot.runs || []),
        ...(snapshot.evaluations || []),
      ].find((r) => r.path === path);
      return {
        path,
        config: r?.config,
        settings: r?.settings,
      };
    });
    $("raw-config").textContent = JSON.stringify(raw, null, 2);
  }

  function showPoint(point) {
    const e = point.e,
      row = point.row || {},
      value = point.y,
      source =
        point.kind === "training" ? "Training history" : "Benchmark evaluation";
    const step = e?.checkpoint?.step ?? row._step,
      tokens = e?.checkpoint?.tokens ?? row.tokens;
    const details = [
      ["Source", source],
      ["Training run", originalRunName(point.run)],
      ["Display label", runName(point.run)],
      ["Run ID", runFor(point.run).id],
      ["Checkpoint update", exact(step)],
      ["Training tokens", exact(tokens)],
    ];
    if (e)
      details.push(
        ["Evaluation run", e.name || e.id],
        ["Inference depth", String(evalDepth(e) ?? "Not logged")],
        ["Readout", String(e.settings?.readout ?? "Not logged")],
        ["Protocol", proto(e, point.metric)],
        ["Checkpoint SHA", e.checkpoint?.sha256 || "Not logged"],
      );
    else if (finite(row["eval/t_eval"]))
      details.push(["Validation horizon", `T = ${row["eval/t_eval"]}`]);
    if (point.xMetric)
      details.push([metricLabel(point.xMetric), exact(point.x)]);
    if (finite(point.trainingHorizon))
      details.push([
        "Training validation horizon",
        `T = ${point.trainingHorizon}`,
      ]);
    if (point.item) details.push(["Dataset / item", point.item]);
    $("point-title").textContent = point.item
      ? "Dataset measurement"
      : "Measurement details";
    $("point-content").innerHTML =
      `<div class="point-metric">${esc(metricLabel(point.metric))}</div><div class="point-value">${esc(exact(value))}</div><p class="hint">Full source precision</p><dl class="point-definition">${details.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>${e ? `<div class="status-list">${statusPills(e)}</div>` : ""}<p style="margin-top:20px"><a class="button" href="${wbLink(e?.path || point.run)}" target="_blank" rel="noopener noreferrer">Open source in W&B ↗</a></p><details class="native-details"><summary>Inspect ${e ? "evaluation settings" : "source history row"}</summary><pre>${esc(JSON.stringify(e ? { settings: e.settings, protocols: e.protocols, checkpoint: e.checkpoint } : row, null, 2))}</pre></details>`;
    $("point-dialog").showModal();
  }
  async function exportHtml() {
    if (busy || !snapshot || !activeRuns().length) return;
    if (
      state.selected.some(
        (path) => !snapshot.runs.some((run) => run.path === path),
      )
    ) {
      notice(
        "Load every selected run before exporting this comparison.",
        "error",
      );
      return;
    }
    setBusy(true, "Preparing your portable HTML comparison…");
    try {
      let blob;
      if (offline) {
        // Re-export without a service: replace only the data scripts in this document.
        const clone = document.documentElement.cloneNode(true);
        for (const dialog of clone.querySelectorAll("dialog"))
          dialog.removeAttribute("open");
        clone.querySelector("#busy")?.setAttribute("hidden", "");
        const dataScript = clone.querySelector("#explorer-snapshot");
        const viewScript = clone.querySelector("#explorer-view");
        if (!dataScript || !viewScript)
          throw Error(
            "To export a new snapshot, open this comparison in the live explorer.",
          );
        const safe = (v) =>
          JSON.stringify(v)
            .replace(/</g, "\\u003c")
            .replace(/\u2028/g, "\\u2028")
            .replace(/\u2029/g, "\\u2029");
        dataScript.textContent = `window.EXPLORER_SNAPSHOT=${safe(snapshot)};`;
        viewScript.textContent = `window.EXPLORER_VIEW=${safe({ ...state, zoom })};`;
        for (const id of [
          "view-content",
          "param-table",
          "point-content",
          "raw-config",
          "run-list",
          "fullscreen-plot-host",
          "run-style-controls",
        ])
          clone.querySelector(`#${id}`).replaceChildren();
        blob = new Blob(["<!doctype html>\n", clone.outerHTML], {
          type: "text/html",
        });
      } else
        blob = await (
          await api("/api/export", {
            snapshot,
            view: {
              ...state,
              zoom,
            },
          })
        ).blob();
      const url = URL.createObjectURL(blob),
        link = document.createElement("a");
      link.href = url;
      link.download = `fond-comparison-${new Date().toISOString().slice(0, 10)}.html`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 3000);
    } catch (error) {
      notice(error.message, "error");
    } finally {
      setBusy(false);
    }
  }
  $("browse-form").onsubmit = (e) => {
    e.preventDefault();
    browse();
  };
  $("load-more").onclick = () => browse(true);
  ["tag-filter", "date-filter", "config-filter"].forEach(
    (id) => ($(id).oninput = renderCatalog),
  );
  $("search").oninput = () => {
    renderCatalog();
    scheduleRunInput();
  };
  $("project").onchange = () => {
    renderCatalog();
    scheduleRunInput();
  };
  $("search").onkeydown = (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    cancelRunInput();
    pendingRunInput = true;
    void addTypedRuns();
  };
  $("run-list").onchange = (e) => {
    if (busy || !e.target.matches("input[type=checkbox]")) return;
    cancelRunInput();
    const path = e.target.value;
    state.selected = e.target.checked
      ? [...new Set([...state.selected, path])]
      : state.selected.filter((p) => p !== path);
    renderCatalog();
    if (snapshot) renderWorkspace();
  };
  $("clear-selection").onclick = () => {
    if (busy) return;
    cancelRunInput();
    state.selected = [];
    renderCatalog();
    if (snapshot) renderWorkspace();
  };
  $("load").onclick = () => loadRuns();
  $("refresh").onclick = () => loadRuns(true);
  $("export").onclick = exportHtml;
  $("selected-legend").onclick = (e) => {
    const button = e.target.closest("[data-remove-run]");
    if (busy || !button) return;
    cancelRunInput();
    state.selected = state.selected.filter(
      (p) => p !== button.dataset.removeRun,
    );
    renderCatalog();
    renderWorkspace();
  };
  document.querySelectorAll("[data-tab]").forEach(
    (el) =>
      (el.onclick = () => {
        state.tab = el.dataset.tab;
        renderWorkspace();
      }),
  );
  ["reference", "readout"].forEach(
    (id) =>
      ($(id).onchange = (e) => {
        state[id] = e.target.value;
        renderWorkspace();
      }),
  );
  $("depth-options").onchange = (event) => {
    if (event.target.type !== "checkbox") return;
    const value = event.target.value;
    state.depthMode = "manual";
    state.depths = [...$("depth-options").querySelectorAll("input:checked")].map((input) => input.value);
    renderWorkspace();
    const checkbox = [...$("depth-options").querySelectorAll("input")].find((input) => input.value === value);
    (checkbox || $("depth-picker").querySelector("summary")).focus();
  };
  for (const mode of ["longest", "all"])
    $(`depth-${mode}`).onclick = () => {
      state.depthMode = mode;
      state.depths = [];
      renderWorkspace();
    };
  $("run-name-mode").onchange = (event) => {
    state.runNameMode = event.target.value;
    renderWorkspace();
    if ($("compare-dialog").open) renderComparison();
  };
  $("compare").onclick = () => {
    renderComparison();
    $("compare-dialog").showModal();
  };
  $("differences-tab").onclick = () => {
    compareMode = "differences";
    renderComparison();
  };
  $("shared-tab").onclick = () => {
    compareMode = "shared";
    renderComparison();
  };
  document.querySelectorAll("[data-compare-source]").forEach(
    (el) =>
      (el.onclick = () => {
        compareSource = el.dataset.compareSource;
        renderComparison();
      }),
  );
  $("param-search").oninput = renderComparison;
  $("show-raw").onclick = () => {
    $("raw-config").hidden = !$("raw-config").hidden;
    $("show-raw").textContent = $("raw-config").hidden
      ? "Inspect raw configuration"
      : "Hide raw configuration";
  };
  document
    .querySelectorAll(".close-dialog")
    .forEach((el) => (el.onclick = () => el.closest("dialog").close()));
  document.querySelectorAll("dialog").forEach((el) =>
    el.addEventListener("click", (event) => {
      if (event.target === el) {
        const rect = el.getBoundingClientRect();
        if (
          event.clientX < rect.left ||
          event.clientX > rect.right ||
          event.clientY < rect.top ||
          event.clientY > rect.bottom
        )
          el.close();
      }
    }),
  );
  $("save-view").onclick = () => {
    $("save-name").value = activeRuns()
      .map((r) => r.id)
      .join(" vs ");
    $("save-dialog").showModal();
  };
  $("save-form").onsubmit = (e) => {
    e.preventDefault();
    const name = $("save-name").value.trim();
    if (name) {
      saveView(name);
      $("save-dialog").close();
    }
  };
  $("saved-views").onchange = async (e) => {
    const saved = savedViews()[e.target.value];
    if (!saved) return;
    cancelRunInput();
    if (
      offline &&
      saved.selected.some((p) => !snapshot.runs.some((r) => r.path === p))
    ) {
      notice(
        "This saved comparison includes runs outside the exported snapshot. Open it in the live explorer.",
        "error",
      );
      return;
    }
    Object.assign(state, structuredClone(defaults), saved);
    Object.assign(state, Data.normalizeDepthSelection(saved));
    delete state.depth;
    for (const key of ["metrics", "overviewMetrics"])
      if (saved[key]?.length && !(key + "Customized" in saved))
        state[key + "Customized"] = true;
    zoom = saved.zoom || {};
    $("project").value = saved.project || defaults.project;
    $("eval-projects").value = saved.evalProjects || "";
    renderCatalog();
    await loadRuns();
  };
  $("reset-zoom").onclick = () => {
    zoom = {};
    document.querySelectorAll(".js-plotly-plot").forEach((el) =>
      Plotly.relayout(el, {
        "xaxis.autorange": true,
        "yaxis.autorange": true,
      }),
    );
  };
  $("project").value = state.project || defaults.project;
  renderSaved();
  if (offline) {
    catalog = snapshot.runs || [];
    if (!state.selected.length) state.selected = catalog.map((r) => r.path);
    $("connection").textContent = "Offline snapshot";
    $("connection").classList.add("offline");
    $("browse-form").hidden = true;
    $("run-input-hint").textContent = "Enter comma-separated run IDs to select runs already included in this snapshot.";
    document.querySelectorAll(".live-only").forEach((el) => (el.hidden = true));
    $("load").innerHTML = 'Apply selection <span id="selection-count">0</span>';
    $("refresh").hidden = true;
    initializeMetrics();
    renderCatalog();
    renderWorkspace();
  } else {
    $("connection").textContent = "Local · W&B read-only";
    renderCatalog();
  }
})();
