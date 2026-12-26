"use strict";

// The model form is a draft. Monitoring and navigation must never select or save a preset.
function createProfilePanel({$, names, text, num, gib, submit}) {
  const fields = {model: "llm-model", context: "context-size", output: "output-size", safety: "safety-size",
    embedding: "bge-device", name: "profile-name", device: "device", limit: "vram-limit"};
  const cpu = "cpu";
  const label = d => d === cpu ? "CPU" : d === "cuda:0" ? "GPU" : d;
  let info, revision, selected, dirty = false, locked = false;
  let draftLimit;
  const same = (a, b) => Object.keys(a).every(k => a[k] === b[k]);

  function tier(v) {
    return Object.keys(info.presets).find(k => {
      const preset = info.presets[k].settings;
      return same(v, info.provider === "ollama" ? {...preset, model: v.model} : preset);
    }) || "custom";
  }

  function summary(v) {
    const prefix = tier(v) === "custom" ? "사용자 지정" : tier(v) + " GB";
    const reranker = v.name === "off" ? "재정렬 끔" : names[v.name] + " " + label(v.device);
    const tokens = v.output ? " (출력 " + num(v.output) + " · 여유 " + num(v.safety) + ")" : "";
    return [prefix, v.model, num(v.context) + " 토큰" + tokens, "BGE " + label(v.embedding),
      reranker, v.limit ? num(v.limit) + " MiB" : "한도 없음"].join(" · ");
  }

  function read() {
    const values = {};
    for (const k of Object.keys(info.saved)) {
      const input = $(fields[k]);
      values[k] = input.type === "number" ? input.valueAsNumber : input.value.trim();
    }
    return values;
  }

  function fill(values) {
    draftLimit = values.limit || 4096;
    for (const [k, value] of Object.entries(values)) $(fields[k]).value = value ?? "";
  }

  function check() {
    if (!info || $("profile").hidden) return;
    const {gpu, server, provider, files, presets} = info;
    const ollama = provider === "ollama";
    const limit = $("vram-limit");
    $("device").disabled = $("profile-name").value === "off";
    const onGpu = $("bge-device").value !== cpu || (!$("device").disabled && $("device").value !== cpu);
    if (!onGpu) limit.value = 0;
    else if (limit.disabled && limit.value === "0") limit.value = draftLimit;
    else if (limit.valueAsNumber > 0 && limit.validity.valid) draftLimit = limit.valueAsNumber;
    limit.disabled = !onGpu;
    const v = read();
    const warnings = [], errors = [];
    const effective = tier(v);
    const ready = !ollama && server.models.includes(v.model);
    for (const button of $("presets").children) {
      button.setAttribute("aria-pressed", button.dataset.tier === selected ? "true" : "false");
    }
    if (info.stale) errors.push("설정 파일이 외부에서 변경되었습니다. 실행기를 다시 시작하세요.");
    else if (revision !== info.revision) errors.push("다른 탭에서 저장했습니다. 변경 취소를 눌러 최신 설정을 불러오세요.");
    if (!v.embedding || !v.device) errors.push("실행 장치를 선택하세요.");
    if (v.name !== "off" && !info.reranking) warnings.push("검색 설정의 재정렬 가중치가 0입니다. 리랭커가 작동하지 않습니다.");
    if (v.name !== "off" && !files[v.name]) errors.push("선택한 KURE 모델 파일을 먼저 준비하세요.");
    if (!files.embedding) warnings.push("BGE-M3 파일이 확인되지 않습니다. 색인 전에 모델 폴더를 확인하세요.");
    if (onGpu) {
      if (!gpu) warnings.push("CUDA를 확인할 수 없습니다. GPU 실행 전 드라이버와 PyTorch를 확인하세요.");
      else {
        const byAlias = !ollama && Object.keys(presets).find(id => presets[id].settings.model === v.model);
        const target = Number(effective) || Number(selected) || Number(byAlias);
        const recommended = presets[gpu.recommended];
        if (target && target > (gpu.recommended || 0)) warnings.push("선택한 프로필이 GPU 용량을 초과합니다.");
        else if (recommended && v.context > recommended.settings.context) warnings.push("권장 컨텍스트보다 큽니다. LLM 실행 후 남은 VRAM을 확인하세요.");
        if (v.limit > gpu.total) errors.push("RAG 한도가 전체 VRAM보다 큽니다.");
        else if (v.limit > gpu.free + gpu.reserved) warnings.push("현재 여유 VRAM과 RAG 예약량의 합이 설정 한도보다 작습니다.");
      }
    }
    if (ollama) {
      if (!server.models.includes(v.model) && (server.models.length || v.model !== info.saved.model)) {
        errors.push("설치된 Ollama 모델명을 선택하세요.");
      }
    } else {
      if (v.context <= v.output + v.safety) errors.push("출력과 여유분을 제외한 입력 공간이 필요합니다.");
      else if (ready && server.context && v.context > server.context) {
        const slot = "현재 서버 슬롯은 " + num(server.context) + " 토큰입니다. ";
        warnings.push(slot + (server.context <= v.output + v.safety ?
          "입력 공간이 없어 답변을 생성할 수 없습니다. 출력과 여유분을 줄이거나 서버 슬롯을 늘리세요." :
          "실제 입력은 서버 한도로 제한됩니다."));
      }
      if (server.models.length && !ready) warnings.push("서버의 모델 별칭과 다릅니다. 답변 생성 전에 외부 서버를 맞춰 주세요.");
    }
    if (ready && !server.context) warnings.push("서버 슬롯 크기를 확인할 수 없습니다. 답변 생성 전에 /props 응답을 확인하세요.");
    if (!server.models.length) warnings.push("LLM 서버에서 모델을 확인하지 못했습니다. 근거 검색은 별도로 사용할 수 있습니다.");
    const notes = $("profile-warnings");
    notes.hidden = !(warnings.length || errors.length);
    notes.replaceChildren(...errors.map(s => text("div", s, "profile-error")), ...warnings.map(s => text("div", s)));
    const preset = presets[selected];
    const capacity = ready && server.context ? Math.min(server.context, v.context) : v.context;
    const budget = !ollama && v.context > v.output + v.safety ?
      (ready && server.context ? "현재 서버 입력 예산 " : "설정상 입력 예산 ") +
      num(Math.max(0, capacity - v.output - v.safety)) + " 토큰" : "";
    $("profile-note").textContent = [preset ? "권장 LLM " + preset.guide : "사용자 지정", budget,
      "저장 후 Stop.bat → Start.bat 순으로 실행"].filter(Boolean).join(" · ");
    $("profile-fields").disabled = locked;
    $("save-profile").disabled = locked || errors.length > 0 || same(v, info.saved);
    $("reset-profile").disabled = !dirty;
  }

  function choose(id) {
    selected = id;
    dirty = true;
    if (info.presets[id]) {
      const values = {...info.presets[id].settings};
      if (info.provider === "ollama") values.model = $("llm-model").value;
      fill(values);
    }
    check();
  }

  function reset() {
    revision = info.revision;
    dirty = false;
    selected = tier(info.saved);
    fill(info.saved);
    check();
  }

  function update(next) {
    const redraw = !info || next.gpu?.recommended !== info.gpu?.recommended;
    info = next;
    const {gpu, current, saved, files, presets, provider, server} = info;
    const ollama = provider === "ollama";
    $("hardware").textContent = gpu ? gpu.name + " · CUDA 0　전체 " + gib(gpu.total) + "　사용 가능 " + gib(gpu.free) :
      "GPU 정보 없음 · 수동으로 설정할 수 있습니다.";
    $("gpu-hint").textContent = gpu?.recommended ? gpu.recommended + " GB 권장" : "수동 선택";
    const active = $("active-profile");
    active.replaceChildren();
    for (const [heading, v] of [["실행 중", current], ["다음 시작", saved]]) {
      const line = text("div", "");
      line.append(text("b", heading), text("span", summary(v)));
      active.append(line);
    }
    const manual = current.name === "custom" || [current.device, current.embedding].some(d =>
      ![cpu, "cuda:0", "cuda", "auto"].includes(d));
    $("profile").hidden = manual;
    $("profile-status").textContent = manual ? "사용자 지정 경로와 추가 GPU는 runtime.yaml에서 관리하세요." :
      (!same(current, saved) ? "저장한 설정은 다음 시작 때 적용됩니다. " : "") +
      (ollama ? "Ollama는 설치된 모델을 사용합니다. 프로필을 골라도 모델명은 유지됩니다." :
        "외부 llama-server는 직접 실행하세요. 저장해도 서버의 모델과 슬롯은 바뀌지 않습니다.");
    if (manual) return;
    if (redraw) {
      const buttons = $("presets");
      buttons.replaceChildren();
      for (const id of [...Object.keys(presets), "custom"]) {
        const preset = presets[id];
        const button = text("button", "");
        button.type = "button";
        button.dataset.tier = id;
        button.onclick = () => choose(id);
        const title = text("strong", preset ? id + " GB" : "사용자 지정");
        if (Number(id) === gpu?.recommended) title.append(text("span", "권장"));
        button.append(title, text("small", preset ? preset.guide + " · " + preset.settings.context / 1024 + "K" : "직접 입력"));
        buttons.append(button);
      }
    }
    $("llm-label").textContent = ollama ? "Ollama 모델명" : "llama-server 모델 별칭";
    $("served-models").replaceChildren(...server.models.map(id => new Option(id, id)));
    for (const id of ["output-size", "safety-size"]) {
      $(id).disabled = ollama;
      $(id).parentElement.hidden = ollama;
    }
    const checks = $("profile-checks");
    checks.replaceChildren();
    for (const k of ["embedding", "nano", "base"]) {
      const name = k === "embedding" ? "BGE-M3" : names[k];
      checks.append(text("span", name + (files[k] ? " 확인" : " 미확인"), files[k] ? "found" : ""));
    }
    checks.append(text("span", (ollama ? "Ollama · " : "llama-server · ") +
      (server.models.length ? server.models.slice(0, 3).join(", ") : "미확인") +
      (server.context ? " · " + num(server.context) + " 토큰" : ""), server.models.length ? "found" : ""));
    if (dirty) check();
    else reset();
  }

  $("reset-profile").onclick = reset;
  $("profile").oninput = () => { dirty = true; selected = "custom"; check(); };
  $("profile").onsubmit = event => {
    event.preventDefault();
    if (!locked && !$("save-profile").disabled) submit("vram", {settings: read(), revision});
  };
  return {update, busy(value) { locked = value; $("profile-fields").disabled = value; },
    saved() { dirty = false; }};
}
