"use strict";

(() => {
  const $ = id => document.getElementById(id);
  const names = {
    ready: "완료", excluded: "제외", failed: "실패", queued: "대기", indexing: "색인 중",
    add: "신규", metadata: "정보 변경", update: "본문 변경", restore: "복구",
    exclude: "검색 제외", retry: "재시도", reindex: "재색인", busy: "처리 중",
    work: "Work", equipment: "Equipment", reference: "Reference",
    nano: "KURE Nano", base: "KURE Base", off: "사용 안 함", custom: "사용자 모델",
    configured: "현재 설정", lexical: "키워드", hybrid: "Hybrid", reranked: "재정렬",
    preview: "변경 확인", scan: "폴더 동기화", auto: "자동 색인", evaluate: "품질 평가",
    diagnose: "실모델 진단", upload: "문서 추가", profile: "모델 설정 저장", vram: "실행 프로필 저장", document: "문서 처리"
  };
  const subtitles = {
    search: $("subtitle").textContent,
    docs: "문서를 등록하고 검색에 사용할 자료를 관리합니다.",
    index: "자동 감시 상태와 변경 예정 문서를 확인합니다.",
    model: "GPU 용량에 맞춰 검색 모델과 LLM 설정을 관리합니다.",
    system: "메모리 사용량과 최근 답변의 토큰 사용량을 확인합니다.",
    quality: "같은 질문에 필요한 근거가 검색과 전달 과정에서 유지되는지 평가합니다."
  };
  const num = n => n == null ? "–" : n.toLocaleString("ko-KR");
  const pct = n => n == null ? "–" : (n * 100).toFixed(1) + "%";
  const gib = n => n == null ? "–" : (n / 1024).toFixed(1) + " GiB";
  const date = d => d ? new Date(d).toLocaleString("sv-SE").slice(0, 16) : "기록 없음";
  const text = (tag, content, cls) => {
    const el = document.createElement(tag);
    el.textContent = content;
    if (cls) el.className = cls;
    return el;
  };
  const pageSize = 10;
  let key, view = "search", index = 0, data, timer, waiting, loading = false;
  const profiles = createProfilePanel({$, names, text, num, gib, submit});
  let docSnapshot = "", reportId;

  function feedback(message, error = false) {
    $("feedback").textContent = message;
    $("feedback").hidden = !message;
    $("feedback").classList.toggle("error", error);
  }

  async function api(action, payload = {}, token = key) {
    const reply = await fetch("/v1/manage/" + action, {
      method: "POST", redirect: "error", cache: "no-store",
      headers: {"Content-Type": "application/json", Authorization: "Bearer " + token},
      body: JSON.stringify(payload)
    });
    const result = await reply.json();
    if (reply.status === 401 || reply.status === 404) {
      key = null;
      sessionStorage.removeItem("equipment-console");
    }
    if (!reply.ok) throw new Error(result.error || "관리 서비스 연결을 확인하세요.");
    return result;
  }

  function go(page) {
    const button = document.querySelector('[data-page="' + page + '"]');
    if (button.hidden) return;
    view = page;
    document.querySelectorAll(".page").forEach(el => { el.hidden = el.id !== page; });
    document.querySelectorAll("[data-page]").forEach(el => el.removeAttribute("aria-current"));
    button.setAttribute("aria-current", "page");
    $("page-title").textContent = button.textContent;
    $("subtitle").textContent = subtitles[page];
    $("refresh").hidden = page === "search";
    $("show-upload").hidden = page !== "docs";
    feedback("");
    window.scrollTo(0, 0);
    if (key) refresh();
  }

  function pair(parent, label, value) {
    const row = text("div", "", "info-row");
    row.append(text("span", label), text("strong", value));
    parent.append(row);
  }

  function documents() {
    if (!data) return;
    const q = $("filter").value.trim().toLowerCase(), area = $("area").value, status = $("status").value;
    const rows = data.documents.filter(d =>
      (d.filename + " " + d.revision).toLowerCase().includes(q) &&
      (!area || area === (d.domain || "other")) &&
      (!status || status === d.status || (status === "running" && ["queued", "indexing"].includes(d.status))));
    index = Math.min(index, Math.max(0, Math.ceil(rows.length / pageSize) - 1));
    const start = index * pageSize;
    $("list-total").textContent = num(rows.length);
    $("prev").disabled = !index;
    $("next").disabled = start + pageSize >= rows.length;
    $("page-range").textContent = rows.length ?
      (start + 1) + "–" + Math.min(start + pageSize, rows.length) + " / " + num(rows.length) + "개" : "0개";
    const snapshot = JSON.stringify([start, rows.length, rows.slice(start, start + pageSize)]);
    if (snapshot === docSnapshot) return;
    docSnapshot = snapshot;
    const list = $("documents");
    list.replaceChildren();
    if (!rows.length) {
      const cell = text("td", data.documents.length ? "조건에 맞는 문서가 없습니다." :
        "등록된 문서가 없습니다. 문서 추가를 눌러 첫 파일을 등록하세요.", "empty-cell");
      cell.colSpan = 6;
      list.append(text("tr", ""));
      list.lastChild.append(cell);
    }
    for (const d of rows.slice(start, start + pageSize)) {
      const tr = document.createElement("tr");
      const name = text("td", ""), file = text("div", "", "file");
      const ext = d.filename.split(".").pop().toUpperCase();
      const meta = text("div", "");
      const size = d.size < 1048576 ? Math.ceil(d.size / 1024) + " KB" : (d.size / 1048576).toFixed(1) + " MB";
      const revisionState = {review: "검토 중", obsolete: "구개정"}[d.document_status];
      meta.append(text("strong", d.filename), text("small", [size, d.revision, revisionState].filter(Boolean).join(" · ")));
      file.append(text("span", ext, "format " + ext), meta);
      name.append(file);
      const statusCell = text("td", "");
      statusCell.append(text("span", names[d.status] || d.status, "pill " + d.status));
      if (d.blocks_search) statusCell.append(text("small", "해당 범위 검색 일시 중단", "issue"));
      if (d.error) statusCell.append(text("small", d.error, "issue"));
      const actions = text("td", "");
      let choices = [];
      if (d.status === "ready") choices = ["reindex", "exclude"];
      if (d.status === "excluded" && d.manual_excluded) choices = ["restore"];
      if (d.status === "failed") choices = ["retry"];
      for (const operation of choices) {
        const button = text("button", names[operation], "mini job");
        button.setAttribute("aria-label", d.filename + " " + names[operation]);
        button.disabled = Boolean(waiting || data.job.busy);
        button.onclick = () => {
          if (operation === "exclude" && !confirm(d.filename + " 문서를 검색에서 제외할까요? 원본 파일은 유지됩니다.")) return;
          submit("document", {id: d.id, version: d.version, operation});
        };
        actions.append(button);
      }
      if (d.status === "excluded" && !d.manual_excluded) actions.append(text("small", "원본 재배치 필요"));
      const chunks = text("td", num(d.chunks));
      if (d.index_consistent === false) chunks.append(text("small", "마지막 확정 수량 · 동기화 미완료", "issue"));
      else if (d.chunks && d.status !== "ready") chunks.append(text("small", "마지막 확정 수량"));
      tr.append(name, text("td", names[d.domain] || "미분류"), statusCell, chunks,
        text("td", date(d.updated_at)), actions);
      list.append(tr);
    }
  }

  function indexing() {
    const counts = data.counts;
    $("scan-info").textContent = data.interval + "초마다 폴더 확인  ·  최근 동기화 " + date(data.last_scan);
    const info = $("index-summary");
    info.replaceChildren();
    for (const k of ["ready", "queued", "indexing", "failed", "excluded"]) pair(info, names[k], num(counts[k] || 0));
    const preview = data.preview, plan = $("plan");
    plan.replaceChildren();
    if (preview) {
      for (const c of preview.changes) pair(plan, c.file, names[c.action] || c.action);
      if (!preview.changes.length) plan.textContent = preview.errors.length ? "검사 오류를 확인하세요." : "변경 사항이 없습니다.";
    } else plan.textContent = "변경 미리보기를 실행하면 예정된 작업이 표시됩니다.";
    const errors = [...new Set([...data.errors, ...(preview?.errors || []),
      ...data.documents.filter(d => d.error).map(d => d.filename + " · " + d.error)])];
    $("scan-errors").replaceChildren(...errors.map(e => text("p", e, "issue")));
    if (!errors.length) $("scan-errors").textContent = "현재 보고된 오류가 없습니다.";
  }

  function model(id, title, info) {
    const card = $(id);
    card.replaceChildren(text("h3", title));
    if (!info) {
      card.append(text("p", "재정렬이 꺼져 있습니다."));
      return;
    }
    pair(card, "로딩 상태", info.loaded ? "로드 완료" : "대기 중");
    pair(card, "요청 장치", info.requested_device || "자동");
    pair(card, "실행 장치", info.loaded ? info.device || "자동" : "–");
    pair(card, "로딩 횟수", num(info.load_count));
    pair(card, "배치 크기", num(info.batch_size));
    pair(card, "메모리 부족 발생", num(info.oom_count));
    if (info.memory_unavailable) pair(card, "GPU 메모리", "조회 실패 · 장치를 확인하세요.");
    if (info.fallback) pair(card, "CPU 전환 사유", info.fallback);
  }

  function meter(id, title, info) {
    const card = $(id);
    card.replaceChildren(text("h3", title));
    if (!info?.total) {
      card.append(text("p", "현재 사용량을 확인할 수 없습니다. 장치를 확인하세요."));
      return;
    }
    const bar = document.createElement("progress");
    bar.setAttribute("aria-label", title);
    bar.max = info.total;
    bar.value = info.total - info.free;
    card.append(text("strong", gib(bar.value) + " / " + gib(bar.max), "figure"), bar);
    pair(card, "사용 가능", gib(info.free));
  }

  function resources(r, info) {
    model("embedding", "BGE-M3 · 임베딩", r.embedding);
    model("reranker", (names[r.current.name] || r.current.name) + " · 재정렬", r.reranker);
    meter("ram", "시스템 RAM", r.ram);
    const device = [r.embedding, r.reranker].find(m => m?.total_mib && (!info.gpu || m.gpu_index === 0));
    const board = info.gpu?.name || (device && "CUDA " + device.gpu_index);
    meter("gpu", "GPU 메모리" + (board ? " · " + board : ""),
      info.gpu || (device && {total: device.total_mib, free: device.free_mib}));
    if (device) {
      pair($("gpu"), "RAG 프로세스 예약량", gib(device.reserved_mib));
      pair($("gpu"), "RAG 프로세스 한도", gib(device.effective_limit_mib));
    }
    const tokens = $("tokens");
    tokens.replaceChildren(text("h3", r.llm_name + " · 토큰"));
    pair(tokens, "설정된 컨텍스트", num(info.current.context));
    pair(tokens, "출력 예산 / 여유분", num(r.llm?.output_tokens) + " / " + num(r.llm?.safety_tokens));
    pair(tokens, "최근 답변 입력 / 출력", num(r.usage?.prompt_tokens) + " / " + num(r.usage?.completion_tokens));
    if (!r.usage) tokens.append(text("p", "모델 서버가 토큰 사용량을 반환하면 여기에 표시됩니다."));
  }

  function evaluation() {
    const q = data.quality;
    if (reportId === q?.finished) return;
    reportId = q?.finished;
    const report = $("report");
    report.replaceChildren();
    $("export").hidden = !q;
    if (!q) return;
    if (q.mode === "diagnose") {
      renderDiagnostics(report, q, {text, pair, pct, num, names, date});
      return;
    }
    report.append(text("p", date(q.finished) + (q.mode === "demo" ? " · 임시 문서와 키워드 색인 사용" : " · 현장 색인 사용")));
    for (const [mode, m] of Object.entries(q.summary.profiles)) {
      const block = text("div", "", "summary");
      block.append(text("h4", names[mode]));
      pair(block, "통과 / 전체", (m.cases - m.failed) + " / " + m.cases);
      pair(block, "첫 결과 적중률", pct(m.hit_at_1));
      pair(block, "필수 근거 전달률", pct(m.context_recall));
      pair(block, "보류 판단 성공률", pct(m.hold_pass_rate));
      pair(block, "응답 시간 P95", num(Math.round(m.p95_context_ms)) + " ms");
      report.append(block);
    }
    const diff = q.summary.rerank_comparison;
    if (diff) pair(report, "재정렬 후 개선 / 회귀", diff.improvements + " / " + diff.regressions);
    for (const fail of q.failures) pair(report, names[fail.mode] + " · " + fail.case, fail.reasons.join(" "));
  }

  function busy(value) {
    profiles.busy(value);
    document.querySelectorAll(".job").forEach(button => { button.disabled = value; });
  }

  async function refresh() {
    if (!key || loading) return;
    clearTimeout(timer);
    loading = true;
    const requested = waiting;
    try {
      data = await api("status");
      $("project").textContent = data.project;
      const job = data.job;
      const finished = data.last_job;
      if (finished && finished.id === waiting) {
        feedback(finished.error || names[finished.action] + " 완료", Boolean(finished.error));
        if (finished.action === "vram" && !finished.error) profiles.saved();
        waiting = null;
      } else if (requested && requested === waiting && job.id !== requested) {
        // Another management tab may already have completed a newer job between polls.
        waiting = null;
        feedback("다른 작업으로 상태가 갱신됐습니다. 목록에서 결과를 확인하세요.");
      }
      $("progress").hidden = !job.busy;
      if (job.busy) {
        $("task-name").textContent = names[job.action] + " 진행 중";
        const meter = $("job-progress");
        if (job.total) {
          meter.max = job.total;
          meter.value = job.done;
        } else meter.removeAttribute("value");
        $("task-value").textContent = job.total ? job.done + " / " + job.total : "준비 중";
      }
      busy(job.busy || Boolean(waiting));
      const counts = data.counts;
      $("doc-total").textContent = num(data.documents.length);
      $("doc-ready").textContent = num(counts.ready || 0);
      $("doc-running").textContent = num((counts.indexing || 0) + (counts.queued || 0));
      $("doc-failed").textContent = num(counts.failed || 0);
      documents();
      indexing();
      evaluation();
      if (view === "model" || view === "system") {
        const [r, info] = await Promise.all([api("resources"), api("profiles")]);
        profiles.update(info);
        resources(r, info);
      }
    } catch (error) {
      feedback(error.message, true);
    } finally {
      loading = false;
      if (key && (view !== "search" || waiting || data?.job.busy)) {
        timer = setTimeout(refresh, waiting || data?.job.busy ? 850 : 5000);
      }
    }
  }

  async function submit(action, payload) {
    if (waiting) return;
    busy(true);
    feedback("");
    try {
      const task = await api(action, payload);
      waiting = task.id;
      if (action === "upload") {
        $("upload").close();
        $("file").value = "";
      }
      refresh();
    } catch (error) {
      if (action === "upload") $("upload").close();
      busy(false);
      feedback(error.message, true);
    }
  }

  document.querySelectorAll("[data-page]").forEach(b => b.onclick = () => go(b.dataset.page));
  document.querySelectorAll(".example").forEach(b => b.onclick = () => {
    $("query").value = b.textContent;
    $("query").focus();
  });
  $("refresh").onclick = () => { feedback(""); refresh(); };
  for (const id of ["filter", "area", "status"]) $(id).oninput = () => { index = 0; documents(); };
  $("prev").onclick = () => { index--; documents(); };
  $("next").onclick = () => { index++; documents(); };
  document.querySelectorAll("[data-job]").forEach(b => b.onclick = () => {
    if (b.dataset.job !== "reindex" || confirm("활성 문서 전체를 재색인할까요? 문서 수에 따라 시간이 걸립니다.")) submit(b.dataset.job);
  });
  $("show-upload").onclick = () => {
    if (["work", "equipment", "reference"].includes($("area").value)) $("destination").value = $("area").value;
    $("upload").showModal();
  };
  $("cancel-upload").onclick = () => $("upload").close();
  $("file").onchange = () => $("file").setCustomValidity("");
  $("upload-form").onsubmit = event => {
    event.preventDefault();
    const file = $("file").files[0];
    if (!file?.size || file.size > 10 * 1024 * 1024) {
      $("file").setCustomValidity("1바이트에서 10 MiB 사이의 파일을 선택하세요.");
      $("file").reportValidity();
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if ($("upload").open) submit("upload", {domain: $("destination").value,
        filename: file.name, content_base64: reader.result.split(",")[1]});
    };
    reader.onerror = () => { $("upload").close(); feedback("파일을 읽을 수 없습니다.", true); };
    reader.readAsDataURL(file);
  };
  $("mode").onchange = () => {
    const mode = $("mode").value;
    for (const id of ["rounds-field", "answer-field", "diagnose-hint"]) $(id).hidden = mode !== "diagnose";
    $("cases-field").hidden = mode === "demo" || mode === "diagnose";
    $("cases").required = !$("cases-field").hidden;
  };
  $("evaluate").onsubmit = async event => {
    event.preventDefault();
    const mode = $("mode").value, file = $("cases").files[0];
    if (mode === "diagnose") {
      await submit("diagnose", {rounds: Number($("rounds").value), with_llm: $("diagnose-answer").value === "on"});
      return;
    }
    if (mode !== "demo" && (!file?.size || file.size > 512 * 1024)) {
      feedback("최대 512 KiB의 JSONL 문항 파일을 선택하세요.", true);
      return;
    }
    try {
      await submit("evaluate", {mode, dataset: mode === "demo" ? "" : await file.text()});
    } catch (error) { feedback(error.message, true); }
  };
  $("export").onclick = () => {
    const file = new Blob([JSON.stringify(data.quality.summary, null, 2)], {type: "application/json"});
    const anchor = document.createElement("a");
    anchor.href = URL.createObjectURL(file);
    const kind = data.quality.mode === "diagnose" ? "diagnostics" : "quality";
    anchor.download = "EquipmentRAG-" + kind + "-" + Date.now() + ".json";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(anchor.href), 1000);
  };

  async function init() {
    const match = /^#launch=([a-f0-9]{64})$/.exec(location.hash);
    if (match) history.replaceState(null, "", location.pathname);
    try {
      if (match) {
        key = (await api("open", {}, match[1])).session;
        sessionStorage.setItem("equipment-console", key);
      } else {
        key = sessionStorage.getItem("equipment-console");
        if (!key) return;
        await api("status");
      }
      document.querySelectorAll("[data-page], #admin-title").forEach(el => { el.hidden = false; });
      go("docs");
    } catch (error) { feedback(error.message, true); }
  }
  init();
})();
