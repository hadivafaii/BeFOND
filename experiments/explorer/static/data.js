/* Pure comparison and measurement logic shared by the live and exported explorer. */
(() => {
  "use strict";
  const finite = (value) => typeof value === "number" && Number.isFinite(value);
  const canonical = (value) =>
    JSON.stringify(value, function (key, item) {
      if (item && !Array.isArray(item) && typeof item === "object") {
        return Object.keys(item)
          .sort()
          .reduce((result, name) => {
            result[name] = item[name];
            return result;
          }, {});
      }
      return item;
    });
  const metricKey = (id) => id.slice(2);
  const familyOf = (key) =>
    key
      .replace(/^[TE]:/, "")
      .split("/")[0]
      .replace(/_detailed$/, "");
  const evalDepth = (evaluation) => evaluation.settings?.inference_steps;

  function parseRunInput(value, project) {
    const paths = [], invalid = [];
    for (const entry of value.split(/[,\r\n]+/).map((part) => part.trim()).filter(Boolean)) {
      let path = entry.replace(/^https?:\/\/(?:www\.)?wandb\.ai\//i, "")
        .split(/[?#]/)[0].replace(/^\/+|\/+$/g, "").replace("/runs/", "/");
      if (/^[a-z0-9]{8}$/i.test(path))
        path = `${project.trim()}/${path}`;
      const parts = path.split("/");
      if (parts.length === 3 && parts.every((part) => /^[a-z0-9][\w.-]*$/i.test(part))) paths.push(path);
      else invalid.push(entry);
    }
    return { paths: [...new Set(paths)], invalid };
  }

  function depthValue(evaluation) {
    const value = evalDepth(evaluation);
    const numeric = typeof value === "string" && value.trim() ? Number(value) : value;
    return finite(numeric) ? String(numeric) : "unlogged";
  }

  const sortDepths = (values) => [...new Set(values)].sort((a, b) =>
    a === "unlogged" ? 1 : b === "unlogged" ? -1 : Number(a) - Number(b),
  );
  const availableDepths = (evaluations) => sortDepths(evaluations.map(depthValue));

  function normalizeDepthSelection(view) {
    if (["longest", "all", "manual"].includes(view.depthMode))
      return {
        depthMode: view.depthMode,
        depths: sortDepths((view.depths || []).map((value) =>
          depthValue({ settings: { inference_steps: value } }),
        )),
      };
    // Old exports used "all" by default. They adopt the new automatic longest
    // default; an explicitly selected legacy depth remains a manual selection.
    return view.depth != null && view.depth !== "all"
      ? { depthMode: "manual", depths: [depthValue({ settings: { inference_steps: view.depth } })] }
      : { depthMode: "longest", depths: [] };
  }

  function selectedDepths(evaluations, selection) {
    if (selection.depthMode === "manual") return [...selection.depths];
    const available = availableDepths(evaluations);
    if (selection.depthMode === "all") return available;
    const logged = available.filter((value) => value !== "unlogged");
    return logged.length ? [logged.at(-1)] : [];
  }

  // W&B's standard round-robin palette and name-hash fallback, verified against
  // production/10afe31f1/assets/colors-B4KrWoKR.js. Run indices come from W&B.
  const wandbColors = [
    "#538AE5", "#F0434F", "#479A5F", "#865ED6",
    "#F07FDD", "#E57439", "#87CEBF", "#DC4BDC",
    "#FFB83D", "#5BC5DB", "#229487", "#FAB796",
    "#9BC750", "#AD6F50", "#C2327A", "#A1A9AD",
  ];

  function wandbColor(run) {
    const override = run.display_color;
    // Snapshots can be supplied independently of the Python color validator.
    if (typeof override === "string" && (
      /^#(?:[0-9a-f]{3}|[0-9a-f]{6})$/i.test(override) ||
      /^rgba?\(\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?(?:\s*,\s*(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+))?\s*\)$/i.test(override)
    )) return override;
    let index = run.display_color_index;
    if (!Number.isInteger(index) || index < 0) {
      const id = run.id || run.path?.split("/").at(-1) || "";
      let hash = 0;
      for (let i = 0; i < id.length; i++)
        hash = ((hash << 10) - hash + id.charCodeAt(i)) | 0;
      index = Math.abs(hash);
    }
    return wandbColors[index % wandbColors.length];
  }

  function runStyle(run, overrides = {}, defaultDash = "solid") {
    const bounded = (key, fallback, maximum) => finite(overrides[key])
      ? Math.max(0, Math.min(maximum, overrides[key])) : fallback;
    return {
      color: /^#[0-9a-f]{6}$/i.test(overrides.color || "") ? overrides.color : wandbColor(run),
      dash: ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"].includes(overrides.dash)
        ? overrides.dash : defaultDash,
      alpha: bounded("alpha", 1, 1),
      lineWidth: bounded("lineWidth", 3, 12),
      markerSize: bounded("markerSize", 12, 32),
    };
  }

  function colorHex(color) {
    if (color.startsWith("#")) return color.length === 4
      ? "#" + [...color.slice(1)].map((digit) => digit + digit).join("") : color;
    return "#" + color.match(/[\d.]+/g).slice(0, 3).map((value) =>
      Math.round(Math.min(255, Number(value))).toString(16).padStart(2, "0"),
    ).join("");
  }

  function comparisonSubset(source, selectedPaths) {
    if (!source)
      return {
        run_paths: [],
        groups: [],
        difference_count: 0,
        shared_count: 0,
        ignored_count: 0,
      };
    const indices = (source.run_paths || [])
      .map((path, index) => (selectedPaths.includes(path) ? index : -1))
      .filter((index) => index >= 0);
    const result = {
      run_paths: indices.map((index) => source.run_paths[index]),
      groups: [],
      difference_count: 0,
      shared_count: 0,
      ignored_count: source.ignored_count || 0,
    };
    if (!indices.length) return result;
    result.groups = (source.groups || []).map((group) => {
      const rows = [...(group.differences || []), ...(group.shared || [])]
        .map((row) => ({
          ...row,
          values: indices.map(
            (index) =>
              row.values[index] || {
                present: false,
              },
          ),
        }))
        .filter((row) => row.values.some((value) => value.present));
      const selectedGroup = {
        name: group.name,
        differences: [],
        shared: [],
      };
      for (const row of rows) {
        const diverges =
          new Set(
            row.values.map((value) =>
              value.present ? `present:${canonical(value.value)}` : "missing",
            ),
          ).size > 1;
        selectedGroup[diverges ? "differences" : "shared"].push(row);
        result[diverges ? "difference_count" : "shared_count"]++;
      }
      return selectedGroup;
    });
    return result;
  }

  function defaultMetrics(available) {
    return [
      "E:sae_probes/sae_top1_acc",
      "E:sae_probes/sae_top5_acc",
      "E:ravel/disentanglement_score",
      "T:eval/r2",
      "T:eval/l0",
      "T:eval/exact_free_energy",
      "T:free_energy",
      "T:mse",
    ].filter((metric) => available.includes(metric));
  }

  function conciseRunLabels(runs, comparison, selectedPaths) {
    const selected = runs.filter((run) => selectedPaths.includes(run.path));
    const subset = comparisonSubset(comparison, selectedPaths);
    const aliases = {
      inference_h: "h",
      horizon_dist: "horizon",
      latent_channels: "width",
      num_latents: "width",
      lr: "lr",
      kl_beta: "β",
      r0_budget: "prior budget",
      t_outer: "T",
      t_inner: "inner T",
      inference_prior_retention: "retention",
      inference_prior_mix: "prior mix",
      batch_size: "batch",
      inference_integrator: "integrator",
      seed: "seed",
    };
    const priority = [
      "inference_h",
      "horizon_dist",
      "latent_channels",
      "num_latents",
      "lr",
      "kl_beta",
      "r0_budget",
      "t_outer",
      "t_inner",
      "batch_size",
      "seed",
    ];
    const leaf = (row) => row.key.split("/").at(-1);
    const rank = (row) => {
      const index = priority.indexOf(leaf(row));
      return index < 0 ? priority.length : index;
    };
    const rows = subset.groups
      .flatMap((group) => group.differences)
      .sort((a, b) => rank(a) - rank(b) || a.key.localeCompare(b.key));
    const keyName = (row) => aliases[leaf(row)] || leaf(row);
    const valueText = (value) =>
      !value?.present
        ? "unlogged"
        : value.value === null
          ? "null"
          : typeof value.value === "string"
            ? value.value
            : canonical(value.value);
    const identity = (run) => {
      const id = run.id || run.path.split("/").at(-1);
      return selected.filter(
        (other) => (other.id || other.path.split("/").at(-1)) === id,
      ).length > 1
        ? run.path
        : id;
    };
    const labels = {};
    for (const run of selected) {
      const index = subset.run_paths.indexOf(run.path);
      const parts = rows.map((row) => {
        const key =
          rows.filter((other) => keyName(other) === keyName(row)).length > 1
            ? row.key
            : keyName(row);
        return { key, value: valueText(row.values[index]), rawKey: row.key };
      });
      const compact = parts
        .slice(0, 4)
        .map(
          ({ key, value }) =>
            `${key}=${value.length > 28 ? value.slice(0, 27) + "…" : value}`,
        )
        .join(" · ");
      labels[run.path] = {
        label: compact
          ? compact + (parts.length > 4 ? ` · +${parts.length - 4} more` : "")
          : identity(run),
        full: parts
          .map(({ rawKey, value }) => `${rawKey}=${value}`)
          .join(" · "),
      };
    }
    const counts = new Map();
    for (const item of Object.values(labels))
      counts.set(item.label, (counts.get(item.label) || 0) + 1);
    for (const run of selected)
      if (counts.get(labels[run.path].label) > 1)
        labels[run.path].label += ` · ${identity(run)}`;
    return labels;
  }

  // Never choose a nearest neighbor or the source run's latest summary.
  function trainValues(histories, runPath, key, step) {
    if (!finite(step)) return [];
    return (histories?.[runPath] || [])
      .filter((row) => row._step === step && finite(row[key]))
      .map((row) => ({
        value: row[key],
        row,
      }));
  }

  function lookup(histories, evaluation, id) {
    if (id.startsWith("E:"))
      return finite(evaluation.metrics?.[metricKey(id)])
        ? [
            {
              value: evaluation.metrics[metricKey(id)],
              e: evaluation,
            },
          ]
        : [];
    return trainValues(
      histories,
      evaluation.source_run,
      metricKey(id),
      evaluation.checkpoint?.step,
    );
  }

  function scatterPoints(histories, evaluations, runPaths, xMetric, yMetric) {
    if (!xMetric || !yMetric) return [];
    if (xMetric.startsWith("T:") && yMetric.startsWith("T:")) {
      const points = [];
      for (const run of runPaths) {
        const byStep = new Map();
        const xKey = metricKey(xMetric),
          yKey = metricKey(yMetric);
        for (const row of histories?.[run] || []) {
          if (!finite(row._step)) continue;
          if (!byStep.has(row._step)) byStep.set(row._step, { xs: [], ys: [] });
          const bucket = byStep.get(row._step);
          if (finite(row[xKey])) bucket.xs.push({ value: row[xKey], row });
          if (finite(row[yKey])) bucket.ys.push({ value: row[yKey], row });
        }
        for (const { xs, ys } of byStep.values()) {
          if (xs.length !== 1 || ys.length !== 1) continue;
          if (
            xMetric.startsWith("T:eval/") &&
            yMetric.startsWith("T:eval/") &&
            xs[0].row["eval/t_eval"] !== ys[0].row["eval/t_eval"]
          )
            continue;
          points.push({
            x: xs[0].value,
            y: ys[0].value,
            kind: "training",
            run,
            metric: yMetric,
            row: ys[0].row,
            xMetric,
          });
        }
      }
      return points;
    }
    return evaluations.flatMap((e) => {
      const xs = lookup(histories, e, xMetric),
        ys = lookup(histories, e, yMetric);
      return xs.length === 1 && ys.length === 1
        ? [
            {
              x: xs[0].value,
              y: ys[0].value,
              kind: "evaluation",
              run: e.source_run,
              metric: yMetric,
              e,
              xMetric,
              trainingHorizon:
                xs[0].row?.["eval/t_eval"] ?? ys[0].row?.["eval/t_eval"],
            },
          ]
        : [];
    });
  }

  function trainingGroups(histories, run, metric, xaxis) {
    const groups = new Map(),
      key = metricKey(metric);
    for (const row of histories?.[run] || []) {
      const x = row[xaxis === "tokens" ? "tokens" : "_step"];
      if (!finite(x) || !finite(row[key])) continue;
      const horizon = key.startsWith("eval/") ? row["eval/t_eval"] : null;
      const suffix = horizon == null ? "" : ` · validation T=${horizon}`;
      if (!groups.has(suffix)) groups.set(suffix, []);
      groups.get(suffix).push({
        x,
        y: row[key],
        kind: "training",
        run,
        metric,
        row,
        horizon,
      });
    }
    return [...groups].map(([suffix, points]) => ({
      suffix,
      points: points.sort((a, b) => a.x - b.x),
    }));
  }

  function numericSweepValue(value) {
    return (
      finite(value) ||
      (typeof value === "string" &&
        value.trim() !== "" &&
        Number.isFinite(Number(value)))
    );
  }

  function compareSweepValues(a, b) {
    const aNumeric = numericSweepValue(a),
      bNumeric = numericSweepValue(b);
    if (aNumeric && bNumeric) return Number(a) - Number(b);
    if (aNumeric !== bNumeric) return aNumeric ? -1 : 1;
    if (a === "Infinity" || b === "Infinity")
      return a === b ? 0 : a === "Infinity" ? 1 : -1;
    return String(a).localeCompare(String(b));
  }

  function inferenceAxis(values) {
    if (
      !values.some(
        (value) => typeof value === "string" && !numericSweepValue(value),
      )
    )
      return { type: "linear" };
    const categories = new Map(
      values.map((value) => [
        String(value),
        numericSweepValue(value) ? Number(value) : value,
      ]),
    );
    return {
      type: "category",
      categoryorder: "array",
      categoryarray: [...categories.values()].sort(compareSweepValues),
    };
  }

  function evaluationGroups(
    evaluations,
    metric,
    axis = "tokens",
    inference = false,
  ) {
    const groups = new Map(),
      key = metricKey(metric),
      family = familyOf(metric);
    for (const e of evaluations) {
      const x = inference
        ? axis === "inference_steps"
          ? evalDepth(e)
          : e.settings?.[axis]
        : e.checkpoint?.[axis === "tokens" ? "tokens" : "step"];
      if (
        (!finite(x) && !(inference && typeof x === "string")) ||
        !finite(e.metrics?.[key])
      )
        continue;
      let signature;
      if (inference) {
        // Missing structured protocol means we cannot safely join different hashes.
        const context = structuredClone(
          e.protocol_contexts?.[family] || {
            protocol: e.protocols?.[family] || e.path,
            settings: e.settings,
          },
        );
        if (context.settings) delete context.settings[axis];
        signature = canonical([
          e.source_run,
          e.checkpoint?.sha256 ||
            (finite(e.checkpoint?.step) ? `step:${e.checkpoint.step}` : e.path),
          context,
        ]);
      } else {
        signature = canonical([
          e.source_run,
          e.settings,
          e.protocols?.[family] || e.path,
        ]);
      }
      if (!groups.has(signature))
        groups.set(signature, {
          e,
          points: [],
        });
      groups.get(signature).points.push({
        x,
        y: e.metrics[key],
        kind: "evaluation",
        run: e.source_run,
        metric,
        e,
      });
    }
    return [...groups.values()].map((group) => ({
      ...group,
      points: group.points.sort((a, b) => compareSweepValues(a.x, b.x)),
    }));
  }

  function nativeRows(details, evaluation, family) {
    const cached = details?.[`${evaluation.path}::${family}`];
    if (!cached) return [];
    const payload = cached.payload || cached.data || cached,
      result = [];
    if (family === "ravel") {
      // RAVEL intentionally leaves eval_result_details empty. Its scientific
      // entity/attribute results live beside non-scientific execution metadata.
      for (const [entity, attributes] of Object.entries(
        payload.eval_result_unstructured || {},
      )) {
        if (
          !entity.endsWith("_results") ||
          !attributes ||
          typeof attributes !== "object"
        )
          continue;
        for (const [attribute, metrics] of Object.entries(attributes)) {
          if (!metrics || typeof metrics !== "object") continue;
          for (const [metric, value] of Object.entries(metrics)) {
            if (
              finite(value) &&
              [
                "cause_score",
                "isolation_score",
                "disentangle_score",
                "disentanglement_score",
              ].includes(metric)
            )
              result.push({
                item: `${entity.replace(/_results$/, "")} / ${attribute}`,
                metric,
                value,
                nativePath: `eval_result_unstructured/${entity}/${attribute}/${metric}`,
              });
          }
        }
      }
      return result;
    }

    function walk(value, path, label = "") {
      if (finite(value)) {
        const parts = path.split("/");
        if (parts.at(-1) === "index") return;
        result.push({
          item: label || parts.slice(0, -1).join("/") || "overall",
          metric: parts.slice(2).join("/") || parts.at(-1),
          value,
          nativePath: path,
        });
      } else if (Array.isArray(value)) {
        value.forEach((item, index) =>
          walk(
            item,
            `${path}/${index}`,
            item?.dataset_name ||
              item?.entity ||
              item?.attribute ||
              item?.first_letter ||
              label ||
              String(index),
          ),
        );
      } else if (value && typeof value === "object") {
        for (const [key, item] of Object.entries(value))
          walk(item, path ? `${path}/${key}` : key, label);
      }
    }
    const nativeDetails = payload.eval_result_details ?? payload.details;
    if (nativeDetails !== undefined) walk(nativeDetails, "details");
    return result;
  }

  function datasetRows(evaluation, family, details) {
    const rows = [];
    for (const [key, value] of Object.entries(evaluation.metrics || {})) {
      const parts = key.split("/");
      if (
        parts[0] === `${family}_detailed` &&
        parts.length >= 3 &&
        finite(value)
      )
        rows.push({
          item: parts.slice(1, -1).join("/"),
          metric: parts.at(-1),
          value,
          key,
        });
    }
    const native = nativeRows(details, evaluation, family);
    return [
      ...rows,
      ...native.map((row) => ({ ...row, metric: `native/${row.metric}` })),
    ];
  }

  globalThis.FondExplorerData = {
    parseRunInput,
    depthValue,
    availableDepths,
    normalizeDepthSelection,
    selectedDepths,
    wandbColors,
    wandbColor,
    runStyle,
    colorHex,
    canonical,
    comparisonSubset,
    conciseRunLabels,
    defaultMetrics,
    trainValues,
    lookup,
    scatterPoints,
    trainingGroups,
    evaluationGroups,
    inferenceAxis,
    nativeRows,
    datasetRows,
  };
})();
